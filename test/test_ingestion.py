import os
import runpy
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pymongo.errors import ServerSelectionTimeoutError
from setuptools import find_packages

from us_visa.components.data_ingestion import DataIngestion
from us_visa.configuration.mongo_db_connection import MongoDBClient
from us_visa.constants import COLLECTION_NAME, DATABASE_NAME, MONGODB_URL_KEY
from us_visa.data_access.usvisa_data import USvisaData
from us_visa.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelTrainerConfig,
    TrainingPipelineConfig,
)
from us_visa.exception import USvisaException
from us_visa.pipeline.training_pipeline import TrainPipeline
from us_visa.utils.main_utils import (
    load_numpy_array_data,
    load_object,
    read_yaml_file,
    save_numpy_array_data,
    save_object,
    write_yaml_file,
)

ROOT = Path(__file__).resolve().parents[1]


class IngestionTests(unittest.TestCase):
    def test_repeatable_split_preserves_rows_and_isolates_runs(self):
        cases = pd.DataFrame({
            "case_id": [f"case-{i:03}" for i in range(50)],
            "case_status": ["Denied"] * 15 + ["Certified"] * 35,
            "no_of_employees": [-2] + list(range(1, 50)),
        })
        collection = Mock()
        collection.find.side_effect = [
            frame.assign(_id=frame.index).to_dict("records")
            for frame in (cases, cases.sample(frac=1, random_state=11))
        ]
        client = {DATABASE_NAME: {COLLECTION_NAME: collection}}
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch.object(
            MongoDBClient, "client", client
        ), self.assertLogs(level="WARNING") as logs:
            pipeline = TrainPipeline()
            first = pipeline.start_data_ingestion(input_csv_path=None)
            first_train = Path(first.trained_file_path).read_bytes()
            first_test = Path(first.test_file_path).read_bytes()
            raw = pd.read_csv(pipeline.data_ingestion_config.feature_store_file_path)
            pd.testing.assert_frame_equal(raw, cases)
            second = pipeline.start_data_ingestion(input_csv_path=None)
            self.assertNotEqual(first.trained_file_path, second.trained_file_path)
            self.assertNotEqual(first.test_file_path, second.test_file_path)
            self.assertEqual(first_train, Path(second.trained_file_path).read_bytes())
            self.assertEqual(first_test, Path(second.test_file_path).read_bytes())
            train = pd.read_csv(first.trained_file_path)
            test = pd.read_csv(first.test_file_path)
            self.assertEqual((len(train), len(test)), (40, 10))
            self.assertEqual(test["case_status"].value_counts().to_dict(), {"Certified": 7, "Denied": 3})
            self.assertTrue(set(train["case_id"]).isdisjoint(test["case_id"]))
            combined = pd.concat([train, test]).sort_values("case_id").reset_index(drop=True)
            pd.testing.assert_frame_equal(combined, cases)
        self.assertTrue(any("1 negative employee" in line for line in logs.output))

    def test_rejects_ambiguous_splits_before_writing_files(self):
        cases = pd.DataFrame({
            "case_id": [str(i) for i in range(10)],
            "case_status": ["Denied", "Certified"] * 5,
        })
        invalid_inputs = [
            (cases.drop(columns="case_id"), "Missing split columns"),
            (cases.drop(columns="case_status"), "Missing split columns"),
            (cases.assign(case_id=cases.case_id.replace("1", "0")), "unique"),
            (cases.assign(case_id=cases.case_id.replace("1", None)), "non-null"),
            (cases.assign(case_status=cases.case_status.replace("Denied", None)), "missing case_status"),
        ]
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for frame, message in invalid_inputs:
                with self.subTest(message=message), self.assertRaisesRegex(USvisaException, message):
                    DataIngestion().split_data_as_train_test(frame)
            self.assertEqual(list(Path(".").iterdir()), [])

    def test_empty_collection_produces_no_artifacts(self):
        collection = Mock()
        collection.find.return_value = iter([])
        client = {DATABASE_NAME: {COLLECTION_NAME: collection}}
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch.object(
            MongoDBClient, "client", client
        ):
            with self.assertRaisesRegex(USvisaException, "No records"):
                TrainPipeline().run_pipeline(input_csv_path=None)
            self.assertEqual(list(Path(".").iterdir()), [])

    def test_stage_configs_share_the_supplied_run(self):
        run = TrainingPipelineConfig(timestamp="example")
        validation = DataValidationConfig(training_pipeline_config=run)
        paths = [
            DataIngestionConfig(training_pipeline_config=run).training_file_path,
            validation.data_validation_dir,
            DataTransformationConfig(training_pipeline_config=run).transformed_object_file_path,
            ModelTrainerConfig(training_pipeline_config=run).trained_model_file_path,
        ]
        for path in paths:
            self.assertIn(Path(run.artifact_dir), Path(path).parents)
        self.assertEqual(
            Path(validation.drift_report_file_path),
            Path(run.artifact_dir) / "data_validation" / "drift_report" / "report.yaml",
        )
        self.assertNotEqual(DataIngestionConfig().training_file_path, DataIngestionConfig().training_file_path)

    def test_explicit_database_uses_the_underlying_client(self):
        alternate = Mock()
        alternate.find.return_value = [{"_id": 1, "case_id": "A", "value": "na"}]
        client = {DATABASE_NAME: {}, "other": {"cases": alternate}}
        with patch.object(MongoDBClient, "client", client):
            result = USvisaData().export_collection_as_dataframe("cases", database_name="other")
        alternate.find.assert_called_once_with()
        self.assertEqual(result.columns.tolist(), ["case_id", "value"])
        self.assertTrue(pd.isna(result.loc[0, "value"]))

    def test_no_success_log_if_query_fails(self):
        collection = Mock()
        collection.find.side_effect = RuntimeError("offline")
        with patch.object(MongoDBClient, "client", {DATABASE_NAME: {"cases": collection}}), \
                self.assertNoLogs(level="INFO"), self.assertRaisesRegex(USvisaException, "offline"):
            USvisaData().export_collection_as_dataframe("cases")

    def test_atlas_tls_alert_stops_ingestion_without_falling_back_to_csv(self):
        collection = Mock()
        failure = ServerSelectionTimeoutError("SSL handshake failed: TLSV1_ALERT_INTERNAL_ERROR")
        collection.find.side_effect = failure
        client = {DATABASE_NAME: {COLLECTION_NAME: collection}}
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch.object(
            MongoDBClient, "client", client
        ), patch("us_visa.components.data_ingestion.read_csv") as read_csv:
            with self.assertRaisesRegex(USvisaException, "IP access list") as error:
                TrainPipeline().run_pipeline(input_csv_path=None)
            self.assertIs(error.exception.__cause__, failure)
            read_csv.assert_not_called()
            self.assertFalse(Path("artifact").exists())

    def test_missing_environment_does_not_start_a_connection(self):
        with patch.dict(os.environ), patch.object(MongoDBClient, "client", None), \
                patch("us_visa.configuration.mongo_db_connection.pymongo.MongoClient") as connect:
            os.environ.pop(MONGODB_URL_KEY, None)
            with self.assertRaisesRegex(USvisaException, MONGODB_URL_KEY):
                MongoDBClient()
            connect.assert_not_called()


class ProjectTests(unittest.TestCase):
    def test_template_and_package_discovery(self):
        self.assertIn("us_visa.pipeline", find_packages(where=str(ROOT)))
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            files = runpy.run_path(str(ROOT / "template.py"))["list_of_files"]
            self.assertEqual(len(files), len(set(files)))
            self.assertTrue(Path("us_visa/__init__.py").is_file())
            self.assertTrue(Path("us_visa/pipeline/training_pipeline.py").is_file())
            self.assertTrue(Path("us_visa/configuration/mongo_db_connection.py").is_file())
            self.assertTrue(Path("us_visa/configuration/aws_connection.py").is_file())
            self.assertTrue(Path("us_visa/cloud_storage/aws_storage.py").is_file())
            self.assertTrue(Path("us_visa/entity/s3_estimator.py").is_file())
            self.assertTrue(Path("us_visa/data_access/usvisa_data.py").is_file())
            self.assertTrue(Path("us_visa/entity/estimator.py").is_file())
            self.assertTrue(Path("us_visa/utils/main_utils.py").is_file())
            self.assertFalse(Path("us_visa/__init__.pyus_visa").exists())

    def test_demo_reads_adjacent_dotenv_without_overwriting_environment(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), \
                patch.object(TrainPipeline, "run_pipeline") as run, patch("builtins.print"), \
                patch("sys.argv", ["demo.py", "--mongodb"]):
            demo = Path(tmp) / "demo.py"
            demo.write_bytes((ROOT / "demo.py").read_bytes())
            demo.with_name(".env").write_text(f"{MONGODB_URL_KEY}=from-file\n", encoding="utf-8")
            os.environ.pop(MONGODB_URL_KEY, None)
            runpy.run_path(str(demo), run_name="__main__")
            self.assertEqual(os.environ[MONGODB_URL_KEY], "from-file")
            os.environ[MONGODB_URL_KEY] = "from-environment"
            runpy.run_path(str(demo), run_name="__main__")
            self.assertEqual(os.environ[MONGODB_URL_KEY], "from-environment")
            self.assertEqual(run.call_count, 2)

    def test_writers_support_bare_and_nested_paths(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for folder in (Path("."), Path("nested")):
                data = {"example": 123}
                write_yaml_file(str(folder / "one.yaml"), data)
                self.assertEqual(read_yaml_file(str(folder / "one.yaml")), data)
                save_object(str(folder / "two.pkl"), data)
                self.assertEqual(load_object(str(folder / "two.pkl")), data)
                array = np.array([1, 2, 3])
                save_numpy_array_data(str(folder / "three.npy"), array)
                np.testing.assert_array_equal(load_numpy_array_data(str(folder / "three.npy")), array)

    def test_yaml_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            write_yaml_file("config.yaml", {"old": True})
            with patch("us_visa.utils.main_utils.os.replace", side_effect=OSError("write failed")):
                with self.assertRaises(USvisaException):
                    write_yaml_file("config.yaml", {"new": True}, replace=True)
            self.assertEqual(read_yaml_file("config.yaml"), {"old": True})
            self.assertEqual(list(Path(".").iterdir()), [Path("config.yaml")])
