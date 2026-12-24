import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from demo import main
from us_visa.components.data_validation import DataValidation
from us_visa.constants import DEFAULT_TRAIN_CSV
from us_visa.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from us_visa.entity.config_entity import DataValidationConfig, TrainingPipelineConfig
from us_visa.exception import USvisaException
from us_visa.pipeline.training_pipeline import TrainPipeline
from us_visa.utils.main_utils import read_yaml_file


def cases(prefix):
    return pd.DataFrame({
        "case_id": [f"{prefix}-{i}" for i in range(200)],
        "continent": ["Asia", "Europe"] * 100,
        "education_of_employee": ["High School", "Master's"] * 100,
        "has_job_experience": ["N", "Y"] * 100,
        "requires_job_training": ["N", "Y"] * 100,
        "no_of_employees": range(1, 201),
        "yr_of_estab": list(range(1950, 2000)) * 4,
        "region_of_employment": ["East", "West"] * 100,
        "prevailing_wage": [i + 10000.5 for i in range(200)],
        "unit_of_wage": ["Year", "Hour"] * 100,
        "full_time_position": ["Y", "N"] * 100,
        "case_status": ["Certified", "Denied"] * 100,
    })


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = cases("train")
        self.test = cases("test")
        self.config = DataValidationConfig(TrainingPipelineConfig(artifact_dir=str(self.root)))
        self.ingestion = DataIngestionArtifact(str(self.root / "train.csv"), str(self.root / "test.csv"))
        self.validator = DataValidation(self.ingestion, self.config)

    def run_validation(self):
        self.train.to_csv(self.ingestion.trained_file_path, index=False)
        self.test.to_csv(self.ingestion.test_file_path, index=False)
        return self.validator.initiate_data_validation()

    def assert_rejected_before_drift(self, result):
        self.assertFalse(result.validation_status)
        self.assertIsNone(result.drift_detected)
        self.assertIsNone(result.drift_report_file_path)
        self.assertIsNone(result.valid_train_file_path)
        self.assertIsNone(result.valid_test_file_path)
        self.assertFalse(Path(self.config.drift_report_file_path).exists())

    def test_reports_missing_and_unexpected_columns_once_per_split(self):
        self.train = self.train.drop(columns="continent")
        self.test = self.test.rename(columns={"prevailing_wage": "salary"})
        with patch.object(self.validator, "detect_dataset_drift") as detect:
            result = self.run_validation()
        detect.assert_not_called()
        self.assert_rejected_before_drift(result)
        self.assertEqual(result.message.count("Train missing columns"), 1)
        self.assertIn("continent", result.message)
        self.assertIn("Test missing columns ['prevailing_wage']", result.message)
        self.assertIn("Test unexpected columns ['salary']", result.message)

    def test_extra_column_does_not_report_a_missing_column(self):
        self.test["extra"] = 1
        result = self.run_validation()
        self.assert_rejected_before_drift(result)
        self.assertIn("unexpected", result.message)
        self.assertNotIn("missing", result.message)

    def test_empty_inputs_and_invalid_values_skip_drift(self):
        bad_inputs = [
            (self.test.iloc[:0], "empty"),
            (self.test.assign(prevailing_wage="bad"), "numeric"),
            (self.test.assign(prevailing_wage=float("inf")), "non-finite"),
            (self.test.assign(yr_of_estab=2000.5), "integers"),
            (self.test.assign(no_of_employees=True), "numeric"),
            (self.test.assign(continent=42), "categorical"),
            (self.test.assign(unit_of_wage="   "), "missing"),
            (self.test.assign(prevailing_wage=None), "missing"),
            (self.test.assign(case_id="duplicate"), "duplicate"),
            (self.test.assign(case_status="Pending"), "Certified or Denied"),
            (self.train, "share case IDs"),
        ]
        for frame, reason in bad_inputs:
            with self.subTest(reason=reason):
                self.test = frame
                result = self.run_validation()
                self.assert_rejected_before_drift(result)
                self.assertIn(reason, result.message)
        Path(self.ingestion.test_file_path).write_bytes(b"")
        self.assert_rejected_before_drift(self.validator.initiate_data_validation())

    def test_no_usable_rows_stops_validation(self):
        self.test["no_of_employees"] = -1
        result = self.run_validation()
        self.assert_rejected_before_drift(result)
        self.assertIn("No usable rows", result.message)
        pd.testing.assert_frame_equal(pd.read_csv(result.invalid_test_file_path), self.test)

    def test_quarantine_cannot_leave_a_single_training_class(self):
        self.train.loc[self.train["case_status"] == "Denied", "no_of_employees"] = -1
        result = self.run_validation()
        self.assert_rejected_before_drift(result)
        self.assertIn("both Certified and Denied", result.message)

    def test_valid_and_invalid_rows_preserve_original_splits(self):
        self.train.loc[0, "no_of_employees"] = -9
        self.test.loc[0, "no_of_employees"] = -8
        result = self.run_validation()
        self.assertTrue(result.validation_status)
        for split, original, raw_file in (
            ("train", self.train, self.ingestion.trained_file_path),
            ("test", self.test, self.ingestion.test_file_path),
        ):
            valid = pd.read_csv(getattr(result, f"valid_{split}_file_path"))
            invalid = pd.read_csv(getattr(result, f"invalid_{split}_file_path"))
            pd.testing.assert_frame_equal(valid, original.iloc[1:].reset_index(drop=True))
            pd.testing.assert_frame_equal(invalid, original.iloc[:1])
            pd.testing.assert_frame_equal(pd.read_csv(raw_file), original)

    def test_real_evidently_excludes_ids_and_outcomes(self):
        self.test["case_status"] = "Denied"
        result = self.run_validation()
        self.assertTrue(result.validation_status)
        self.assertIs(result.drift_detected, False)
        self.assertIsNone(result.invalid_train_file_path)
        self.assertIsNone(result.invalid_test_file_path)
        report = read_yaml_file(result.drift_report_file_path)["data_drift"]["data"]
        self.assertEqual(report["comparison"], "train_vs_test")
        self.assertEqual(report["metrics"]["n_features"], 10)
        self.assertEqual(report["metrics"]["n_drifted_features"], 0)
        self.assertIn("yr_of_estab", report["metrics"])
        text = Path(result.drift_report_file_path).read_text(encoding="utf-8")
        for excluded in ("case_status", "case_id", "train-0", "test-0"):
            self.assertNotIn(excluded, text)

    def test_real_dataset_drift_blocks_valid_files_and_keeps_report(self):
        self.test = self.test.assign(
            continent="Asia", has_job_experience="Y", requires_job_training="Y",
            full_time_position="Y", region_of_employment="West", prevailing_wage=90000.5,
        )
        result = self.run_validation()
        self.assertFalse(result.validation_status)
        self.assertIs(result.drift_detected, True)
        report = read_yaml_file(result.drift_report_file_path)["data_drift"]["data"]
        self.assertTrue(report["metrics"]["dataset_drift"])
        self.assertIsNone(result.valid_train_file_path)
        self.assertFalse(Path(self.config.valid_test_file_path).exists())

    def test_historical_reference_compares_the_whole_current_batch(self):
        previous = cases("reference")
        previous.loc[0, "no_of_employees"] = -3
        self.config.reference_file_path = str(self.root / "previous.csv")
        previous.to_csv(self.config.reference_file_path, index=False)
        result = self.run_validation()
        self.assertTrue(result.validation_status)
        report = read_yaml_file(result.drift_report_file_path)["data_drift"]["data"]
        self.assertEqual(report["comparison"], "historical_vs_current")
        self.assertEqual((report["reference_rows"], report["current_rows"]), (199, 400))

    def test_invalid_reference_cannot_silently_fall_back_to_the_split(self):
        self.config.reference_file_path = str(self.root / "previous.csv")
        cases("reference").drop(columns="yr_of_estab").to_csv(self.config.reference_file_path, index=False)
        result = self.run_validation()
        self.assert_rejected_before_drift(result)
        self.assertIn("Reference missing columns", result.message)


class PipelineValidationTests(unittest.TestCase):
    def test_constructor_sets_up_all_stages_for_one_run(self):
        pipeline = TrainPipeline()
        run = pipeline.training_pipeline_config
        self.assertIs(pipeline.data_ingestion_config.training_pipeline_config, run)
        self.assertIs(pipeline.data_validation_config.training_pipeline_config, run)
        self.assertIs(pipeline.data_transformation_config.training_pipeline_config, run)
        self.assertIs(pipeline.model_trainer_config.training_pipeline_config, run)
        self.assertIsNone(pipeline.data_ingestion_artifact)
        self.assertIsNone(pipeline.data_validation_artifact)
        self.assertIsNone(pipeline.data_transformation_artifact)
        self.assertIsNone(pipeline.model_trainer_artifact)
        self.assertIsNone(pipeline.model_evaluation_artifact)
        self.assertIsNone(pipeline.model_pusher_artifact)
        self.assertEqual(pipeline.model_pusher_config.s3_model_key_path, pipeline.model_evaluation_config.s3_model_key_path)

    def test_validation_can_start_with_existing_splits_and_repeat_safely(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            cases("train").to_csv("train.csv", index=False)
            cases("test").to_csv("test.csv", index=False)
            splits = DataIngestionArtifact(trained_file_path="train.csv", test_file_path="test.csv")
            pipeline = TrainPipeline()
            first_run = pipeline.training_pipeline_config

            first = pipeline.start_data_validation(data_ingestion_artifact=splits)
            self.assertTrue(first.validation_status)
            self.assertIs(pipeline.training_pipeline_config, first_run)
            self.assertIs(pipeline.data_ingestion_artifact, splits)

            second = pipeline.start_data_validation(data_ingestion_artifact=splits)
            self.assertTrue(second.validation_status)
            self.assertNotEqual(first.drift_report_file_path, second.drift_report_file_path)
            self.assertTrue(Path(first.drift_report_file_path).is_file())
            self.assertTrue(Path(second.drift_report_file_path).is_file())

    def test_stages_preserve_the_original_exception_and_reset_after_failure(self):
        pipeline = TrainPipeline()
        first_run = pipeline.training_pipeline_config
        failure = ValueError("invalid input")
        with patch("us_visa.pipeline.training_pipeline.DataIngestion", side_effect=failure):
            with self.assertRaises(USvisaException) as error:
                pipeline.start_data_ingestion(input_csv_path="bad.csv")
        self.assertIs(error.exception.__cause__, failure)

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            cases("retry").to_csv("retry.csv", index=False)
            result = pipeline.run_pipeline(input_csv_path="retry.csv")
            self.assertTrue(result.validation_status)
            self.assertNotEqual(first_run.artifact_dir, pipeline.training_pipeline_config.artifact_dir)

    def test_pipeline_shares_run_directory_and_resets_between_runs(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch(
            "us_visa.components.data_ingestion.USvisaData"
        ) as source:
            source.return_value.export_collection_as_dataframe.return_value = cases("batch")
            pipeline = TrainPipeline()
            first = pipeline.run_pipeline(input_csv_path=None)
            first_output = pipeline.data_transformation_artifact
            first_trainer = pipeline.model_trainer_artifact
            second = pipeline.run_pipeline(input_csv_path=None)
            second_output = pipeline.data_transformation_artifact
            second_trainer = pipeline.model_trainer_artifact
            self.assertNotEqual(first_trainer.trained_model_file_path, second_trainer.trained_model_file_path)
            self.assertTrue(Path(first_trainer.trained_model_file_path).is_file())
            self.assertNotEqual(first_output.transformed_train_file_path, second_output.transformed_train_file_path)
            self.assertTrue(Path(first_output.transformed_train_file_path).is_file())
            self.assertTrue(first.validation_status)
            self.assertTrue(second.validation_status)
            self.assertNotEqual(first.drift_report_file_path, second.drift_report_file_path)
            self.assertTrue(Path(first.drift_report_file_path).is_file())
            self.assertIs(second, pipeline.data_validation_artifact)
            root = Path(pipeline.training_pipeline_config.artifact_dir)
            for path in (
                pipeline.data_ingestion_artifact.trained_file_path,
                second.valid_train_file_path, second.valid_test_file_path, second.drift_report_file_path,
                second_output.transformed_train_file_path,
                second_output.transformed_test_file_path,
                second_output.transformed_object_file_path,
                second_trainer.trained_model_file_path,
                second_trainer.report_file_path,
            ):
                self.assertIn(root, Path(path).parents)
                self.assertTrue(Path(path).is_file())

    def test_pipeline_stops_on_schema_failure(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch(
            "us_visa.components.data_ingestion.USvisaData"
        ) as source:
            source.return_value.export_collection_as_dataframe.return_value = cases("batch").drop(columns="continent")
            pipeline = TrainPipeline()
            with self.assertRaisesRegex(USvisaException, "Data validation failed.*continent"):
                pipeline.run_pipeline(input_csv_path=None)
            self.assertFalse(pipeline.data_validation_artifact.validation_status)
            self.assertIsNone(pipeline.data_validation_artifact.drift_report_file_path)
            self.assertIsNone(pipeline.data_transformation_artifact)
            self.assertFalse(Path(pipeline.data_validation_config.data_validation_dir).exists())

    def test_pipeline_stops_on_drift_and_keeps_diagnostic_path(self):
        failure = DataValidationArtifact(False, "Dataset drift detected.", "report.yaml", True)
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch(
            "us_visa.components.data_ingestion.USvisaData"
        ) as source, patch.object(DataValidation, "initiate_data_validation", return_value=failure):
            source.return_value.export_collection_as_dataframe.return_value = cases("batch")
            pipeline = TrainPipeline()
            with self.assertRaisesRegex(USvisaException, "Dataset drift detected"):
                pipeline.run_pipeline(input_csv_path=None)
            self.assertEqual(pipeline.data_validation_artifact.drift_report_file_path, "report.yaml")
            self.assertIsNone(pipeline.data_transformation_artifact)
            self.assertFalse(Path(pipeline.data_transformation_config.data_transformation_dir).exists())
            self.assertIsNone(pipeline.model_trainer_artifact)
            self.assertFalse(Path(pipeline.model_trainer_config.model_trainer_dir).exists())

    def test_cli_defaults_to_bundled_csv_and_skips_credentials(self):
        with patch("demo.load_dotenv") as dotenv, patch.object(TrainPipeline, "run_pipeline") as run, \
                patch("builtins.print"):
            main([])
            run.assert_called_once_with(reference_file_path=None, input_csv_path=DEFAULT_TRAIN_CSV, publish=False)
            dotenv.assert_not_called()
            main(["--mongodb"])
            dotenv.assert_called_once()
            self.assertIsNone(run.call_args.kwargs["input_csv_path"])
            self.assertFalse(run.call_args.kwargs["publish"])

    def test_cli_fails_without_printing_success(self):
        with patch("demo.load_dotenv"), \
                patch.object(TrainPipeline, "run_pipeline", side_effect=USvisaException("bad schema")), \
                patch("builtins.print") as output:
            with self.assertRaisesRegex(SystemExit, "bad schema"):
                main([])
        output.assert_not_called()

    def test_cli_passes_historical_csv_to_the_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch(
            "us_visa.components.data_ingestion.USvisaData"
        ) as source, patch("demo.load_dotenv"), patch("builtins.print"):
            cases("previous").to_csv("reference.csv", index=False)
            source.return_value.export_collection_as_dataframe.return_value = cases("incoming")
            main(["--mongodb", "--reference", "reference.csv", "--no-publish"])
            reports = list(Path("artifact").glob("*/data_validation/drift_report/report.yaml"))
            self.assertEqual(len(reports), 1)
            data = read_yaml_file(reports[0])["data_drift"]["data"]
            self.assertEqual(data["comparison"], "historical_vs_current")
            self.assertEqual((data["reference_rows"], data["current_rows"]), (200, 200))

    def test_local_csv_runs_four_stages_without_credentials_or_mongodb(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch(
            "us_visa.components.data_ingestion.USvisaData"
        ) as mongo, patch("demo.load_dotenv") as dotenv, patch("builtins.print"):
            original = cases("local")
            original.to_csv("input.csv", index=False)
            main(["--csv", "input.csv"])
            mongo.assert_not_called()
            dotenv.assert_not_called()
            runs = list(Path("artifact").iterdir())
            self.assertEqual(len(runs), 1)
            snapshot = runs[0] / "data_ingestion/feature_store/usvisa.csv"
            pd.testing.assert_frame_equal(pd.read_csv(snapshot), original)
            self.assertTrue((runs[0] / "data_validation/drift_report/report.yaml").is_file())
            transformation = runs[0] / "data_transformation"
            self.assertTrue((transformation / "transformed/train.npy").is_file())
            self.assertTrue((transformation / "transformed/test.npy").is_file())
            self.assertTrue((transformation / "transformed_object/preprocessing.pkl").is_file())
            trainer = runs[0] / "model_trainer"
            report = read_yaml_file(trainer / "metrics.yaml")
            self.assertTrue(report["meets_target"])
            self.assertTrue((trainer / "trained_model/model.pkl").is_file())
            self.assertEqual(report["test_rows"], 40)
