import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from demo import main
from us_visa.components.data_drift import DataDrift, FEATURES
from us_visa.entity.config_entity import DataValidationConfig
from us_visa.exception import USvisaException
from us_visa.pipeline.training_pipeline import TrainPipeline
from us_visa.utils.main_utils import read_yaml_file


def sample_cases(size=1200):
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "case_id": [f"case-{i}" for i in range(size)],
        "continent": rng.choice(["Asia", "Europe"], size),
        "education_of_employee": rng.choice(["High School", "Doctorate"], size),
        "has_job_experience": rng.choice(["Y", "N"], size),
        "requires_job_training": rng.choice(["Y", "N"], size),
        "no_of_employees": rng.integers(1, 500, size),
        "yr_of_estab": rng.integers(1900, 1950, size),
        "region_of_employment": rng.choice(["South", "Midwest"], size),
        "prevailing_wage": rng.normal(60000, 5000, size),
        "unit_of_wage": rng.choice(["Year", "Hour"], size),
        "full_time_position": rng.choice(["Y", "N"], size),
        "case_status": rng.choice(["Certified", "Denied"], size),
    })


class DataDriftTests(unittest.TestCase):
    def setUp(self):
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(workdir))
        self.reference = sample_cases()
        self.reference.to_csv("baseline.csv", index=False)

    def test_offline_command_ignores_ids_and_does_not_require_labels(self):
        self.reference.drop(columns=["case_id", "case_status"]).to_csv("batch.csv", index=False)
        with patch("demo.TrainPipeline") as pipeline, redirect_stdout(StringIO()):
            main(["--reference", "baseline.csv", "--current", "batch.csv"])
            pipeline.assert_not_called()
        reports = list(Path("artifact").glob("*/data_validation/drift_report/report.yaml"))
        self.assertEqual(len(reports), 1)
        summary = read_yaml_file(reports[0])
        self.assertFalse(summary["dataset_drift"])
        self.assertEqual(summary["number_of_drifted_columns"], 0)
        self.assertEqual(set(summary["columns"]), set(FEATURES))
        self.assertEqual(len(summary["columns"]), 10)
        self.assertNotIn("case_id", summary["columns"])
        self.assertNotIn("case_status", summary["columns"])
        html = reports[0].with_suffix(".html").read_text(encoding="utf-8")
        self.assertIn("<html", html.lower())

    def test_pipeline_reports_drift_at_threshold_using_whole_feature_store(self):
        shifted = self.reference.copy()
        shifted["no_of_employees"] += 5000
        shifted["yr_of_estab"] += 60
        shifted["prevailing_wage"] += 100000
        shifted["continent"] = shifted["continent"].map({"Asia": "Africa", "Europe": "Oceania"})
        shifted["unit_of_wage"] = shifted["unit_of_wage"].map({"Year": "Week", "Hour": "Month"})
        pipeline = TrainPipeline()
        with patch("us_visa.components.data_ingestion.USvisaData") as source:
            source.return_value.export_collection_as_dataframe.return_value = shifted
            ingestion = pipeline.run_pipeline(reference_path="baseline.csv")
            result = pipeline.data_drift_artifact
            self.assertTrue(result.drift_detected)
            self.assertEqual(result.drift_share, 0.5)
            self.assertEqual(set(result.drifted_columns), {
                "no_of_employees", "yr_of_estab", "prevailing_wage", "continent", "unit_of_wage"
            })
            report = read_yaml_file(result.drift_report_file_path)
            self.assertEqual(report["current"]["rows"], len(shifted))
            self.assertEqual(report["number_of_drifted_columns"], 5)
            run_dir = Path(pipeline.training_pipeline_config.artifact_dir)
            for path in (ingestion.trained_file_path, result.drift_report_file_path, result.html_report_file_path):
                self.assertIn(run_dir, Path(path).parents)
                self.assertTrue(Path(path).is_file())
            pipeline.run_pipeline()
            self.assertIsNone(pipeline.data_drift_artifact)

    def test_small_sample_uses_evidently_test_direction(self):
        # A small-sample significance test detects change with a low p-value.
        reference = sample_cases(150)
        reference.to_csv("small.csv", index=False)
        reference.assign(prevailing_wage=reference.prevailing_wage + 100000).to_csv("batch.csv", index=False)
        result = DataDrift().run("small.csv", "batch.csv")
        self.assertEqual(result.drifted_columns, ("prevailing_wage",))
        self.assertFalse(result.drift_detected)
        self.assertEqual(result.drift_share, 0.1)

    def test_invalid_batches_cannot_generate_a_clean_report(self):
        for frame, message in [
            (self.reference.iloc[:0], "no rows"),
            (self.reference.drop(columns="continent"), "missing drift features"),
            (self.reference.assign(continent=np.nan), "no observations"),
            (self.reference.assign(prevailing_wage="bad"), "invalid numeric"),
        ]:
            with self.subTest(message=message):
                frame.to_csv("batch.csv", index=False)
                with self.assertRaisesRegex(USvisaException, message):
                    DataDrift().run("baseline.csv", "batch.csv")
        self.assertFalse(Path("artifact").exists())

    def test_invalid_share_threshold(self):
        for threshold in [0, -0.5, 1.5]:
            with self.assertRaisesRegex(ValueError, "drift_share_threshold"):
                DataValidationConfig(drift_share_threshold=threshold)
