import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from us_visa.components.data_transformation import DataTransformation
from us_visa.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from us_visa.entity.config_entity import DataTransformationConfig, TrainingPipelineConfig
from us_visa.entity.estimator import USvisaModel
from us_visa.exception import USvisaException
from us_visa.utils.main_utils import load_object, save_object


class DataTransformationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        run = TrainingPipelineConfig(artifact_dir=str(self.root / "run"))
        self.config = DataTransformationConfig(training_pipeline_config=run, reference_year=2024)
        self.validation = DataValidationArtifact(
            validation_status=True,
            message="Validated",
            valid_train_file_path=str(self.root / "train.csv"),
            valid_test_file_path=str(self.root / "test.csv"),
        )
        # Raw ingestion paths are deliberately unavailable. Only validated rows are eligible.
        self.stage = DataTransformation(
            data_ingestion_artifact=DataIngestionArtifact("raw_train.csv", "raw_test.csv"),
            data_transformation_config=self.config,
            data_validation_artifact=self.validation,
        )
        self.train = pd.DataFrame({
            "case_id": [f"train-{i}" for i in range(120)],
            "continent": ["Asia", "Europe"] * 60,
            "education_of_employee": ["High School", "Bachelor's", "Master's", "Doctorate"] * 30,
            "has_job_experience": ["N", "Y"] * 60,
            "requires_job_training": ["N", "Y"] * 60,
            "no_of_employees": range(1, 121),
            "yr_of_estab": list(range(1980, 2010)) * 4,
            "region_of_employment": ["East", "West"] * 60,
            "prevailing_wage": np.arange(120) + 10000.5,
            "unit_of_wage": ["Year", "Hour"] * 60,
            "full_time_position": ["Y", "N"] * 60,
            "case_status": ["Certified"] * 80 + ["Denied"] * 40,
        })
        self.test = self.train.iloc[:12].copy()
        self.test["case_id"] = [f"test-{i}" for i in range(12)]
        self.test["case_status"] = ["Certified", "Denied", "Certified"] * 4
        self.test["prevailing_wage"] += 50000
        self.test.loc[0, "continent"] = "Oceania"
        self.test.loc[4, "education_of_employee"] = "Other"
        self.train.to_csv(self.validation.valid_train_file_path, index=False)
        self.test.to_csv(self.validation.valid_test_file_path, index=False)

    def test_fits_on_training_only_and_preserves_every_test_case(self):
        output = self.stage.initiate_data_transformation()
        processor = load_object(output.transformed_object_file_path)
        features = processor.named_steps["preprocessor"]
        scaler = features.named_transformers_["scale"]
        self.assertEqual(scaler.n_samples_seen_, len(self.train))
        np.testing.assert_allclose(scaler.mean_, [self.train["prevailing_wage"].mean()])
        self.assertEqual(list(scaler.feature_names_in_), ["prevailing_wage"])
        self.assertNotIn("Oceania", features.named_transformers_["one_hot"].categories_[0])

        test = np.load(output.transformed_test_file_path)
        raw = self.test.drop(columns=["case_id", "case_status"])
        np.testing.assert_array_equal(test[:, :-1], processor.transform(raw))
        np.testing.assert_array_equal(test[:, -1], self.test["case_status"].eq("Denied").astype(int))
        ordinal = test[:, features.output_indices_["ordinal"]]
        np.testing.assert_array_equal(ordinal[:5, -1], [0, 1, 2, 3, -1])
        engineered = processor.named_steps["feature_engineering"].transform(self.test)
        np.testing.assert_array_equal(engineered["company_age"], 2024 - raw["yr_of_estab"])
        self.assertTrue({"case_id", "case_status", "yr_of_estab"}.isdisjoint(engineered.columns))

    def test_establishment_year_cannot_exceed_the_saved_reference_year(self):
        output = self.stage.initiate_data_transformation()
        processor = load_object(output.transformed_object_file_path)
        future = self.test.iloc[:1].assign(yr_of_estab=self.config.reference_year + 1)
        with self.assertRaisesRegex(ValueError, "reference year"):
            processor.transform(future)

    def test_training_resampling_is_repeatable(self):
        first = self.stage.initiate_data_transformation()
        train = np.load(first.transformed_train_file_path)
        self.assertGreater(np.count_nonzero(train[:, -1] == 1), 40)
        self.assertTrue(np.isfinite(train).all())
        second = self.stage.initiate_data_transformation()
        np.testing.assert_array_equal(train, np.load(second.transformed_train_file_path))

    def test_saved_model_accepts_raw_features_and_unseen_categories(self):
        output = self.stage.initiate_data_transformation()
        processor = load_object(output.transformed_object_file_path)
        train = np.load(output.transformed_train_file_path)
        test = np.load(output.transformed_test_file_path)
        classifier = DecisionTreeClassifier(random_state=42).fit(train[:, :-1], train[:, -1])
        model_path = str(self.root / "model.pkl")
        save_object(model_path, USvisaModel(processor, classifier))
        raw = self.test.drop(columns=["case_id", "case_status"])
        predictions = load_object(model_path).predict(raw)
        np.testing.assert_array_equal(predictions, classifier.predict(test[:, :-1]))

    def test_failed_validation_or_missing_paths_stop_transformation(self):
        self.validation.validation_status = False
        with self.assertRaisesRegex(USvisaException, "Data validation failed"):
            self.stage.initiate_data_transformation()
        self.validation.validation_status = True
        self.validation.valid_test_file_path = None
        with self.assertRaisesRegex(USvisaException, "validated CSV paths"):
            self.stage.initiate_data_transformation()
        self.assertFalse(Path(self.config.data_transformation_dir).exists())

    def test_unknown_target_stops_transformation_before_writing_files(self):
        self.test.loc[0, "case_status"] = "Pending"
        self.test.to_csv(self.validation.valid_test_file_path, index=False)
        with self.assertRaisesRegex(USvisaException, "Invalid case_status"):
            self.stage.initiate_data_transformation()
        self.assertFalse(Path(self.config.data_transformation_dir).exists())
