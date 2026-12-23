import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from us_visa.components.data_transformation import DataTransformation
from us_visa.components.model_trainer import ModelTrainer
from us_visa.entity.artifact_entity import DataTransformationArtifact
from us_visa.entity.config_entity import ModelTrainerConfig, TrainingPipelineConfig
from us_visa.utils.main_utils import load_object, read_yaml_file, save_object, write_yaml_file


class ModelTrainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.data = DataTransformationArtifact(
            transformed_object_file_path=str(root / "preprocessing.pkl"),
            transformed_train_file_path=str(root / "train.npy"),
            transformed_test_file_path=str(root / "test.npy"),
            valid_train_file_path=str(root / "train.csv"),
            random_state=42,
        )
        self.config = ModelTrainerConfig(
            training_pipeline_config=TrainingPipelineConfig(artifact_dir=str(root)),
            model_config_file_path=str(root / "model.yaml"),
            expected_accuracy=0.80,
        )
        write_yaml_file(self.config.model_config_file_path, {
            "cross_validation": {"folds": 3, "random_state": 42},
            "models": {"KNeighborsClassifier": {
                "grid": {"n_neighbors": [3]},
                "compare_smoteenn": True,
            }},
        })
        self.trainer = ModelTrainer(self.data, self.config)
        train = pd.DataFrame({"wage": np.r_[np.arange(60), np.arange(100, 130)]})
        train.assign(case_status=["Certified"] * 60 + ["Denied"] * 30).to_csv(
            self.data.valid_train_file_path, index=False
        )
        processor = Pipeline([("scale", StandardScaler())]).fit(train)
        save_object(self.data.transformed_object_file_path, processor)
        features, target = DataTransformation.balance_training_data(
            processor.transform(train), pd.Series([0] * 60 + [1] * 30), random_state=42
        )
        np.save(self.data.transformed_train_file_path, np.column_stack((features, target)))
        self.raw_test = pd.DataFrame({"wage": [5] * 5 + [120] * 5})
        self.test_features = processor.transform(self.raw_test)

    def run_with_labels(self, labels):
        test = np.column_stack((self.test_features, labels))
        np.save(self.data.transformed_test_file_path, test)
        return self.trainer.initiate_model_trainer()

    def test_preprocessing_and_resampling_only_see_training_folds(self):
        fit = StandardScaler.fit
        resample = SMOTEENN.fit_resample
        fit_indices = []
        sampled_indices = []

        def record_fit(scaler, features, *args, **kwargs):
            fit_indices.append(tuple(features.index))
            return fit(scaler, features, *args, **kwargs)

        def record_resampling(sampler, features, target):
            sampled_indices.append(tuple(target.index))
            return resample(sampler, features, target)

        with patch.object(StandardScaler, "fit", record_fit), patch.object(SMOTEENN, "fit_resample", record_resampling):
            result = self.run_with_labels([0] * 5 + [1] * 5)
        self.assertEqual(len(fit_indices), 6)
        self.assertEqual(len(sampled_indices), 3)
        self.assertEqual(len(set(sampled_indices)), 3)
        self.assertEqual(set(fit_indices), set(sampled_indices))
        self.assertTrue(all(len(indices) == 60 for indices in fit_indices))
        report = read_yaml_file(result.report_file_path)
        self.assertEqual(report["training_rows"], 90)
        self.assertEqual(report["test_rows"], 10)
        self.assertEqual({row["smoteenn"] for row in report["candidates"]}, {False, True})

    def test_exact_target_passes_and_saved_model_predicts_raw_features(self):
        result = self.run_with_labels([1, 0, 0, 0, 0, 0, 1, 1, 1, 1])
        self.assertTrue(result.meets_target)
        self.assertEqual(result.metric_artifact.accuracy_score, 0.80)
        self.assertEqual(result.baseline_accuracy, 0.50)
        self.assertEqual(result.trained_model_file_path, self.config.trained_model_file_path)
        predictions = load_object(result.trained_model_file_path).predict(self.raw_test)
        np.testing.assert_array_equal(predictions, [0] * 5 + [1] * 5)

    def test_model_beating_the_baseline_is_saved_even_if_it_misses_the_goal(self):
        result = self.run_with_labels([1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(result.cv_accuracy, 1.0)
        self.assertEqual(result.metric_artifact.accuracy_score, 0.70)
        self.assertFalse(result.meets_target)
        self.assertTrue(result.beats_baseline)
        self.assertEqual(result.trained_model_file_path, self.config.trained_model_file_path)
        self.assertTrue(Path(result.trained_model_file_path).is_file())
        self.assertFalse(Path(self.config.candidate_model_file_path).exists())
        report = read_yaml_file(result.report_file_path)
        self.assertEqual(report["test_metrics"]["accuracy_score"], 0.70)
        self.assertFalse(report["meets_target"])
        self.assertTrue(report["beats_baseline"])

    def test_accuracy_must_also_beat_the_training_majority_baseline(self):
        self.test_features[:] = self.test_features[0]
        result = self.run_with_labels([0] * 9 + [1])
        self.assertEqual(result.metric_artifact.accuracy_score, 0.90)
        self.assertEqual(result.metric_artifact.precision_score, 0)
        self.assertEqual(result.baseline_accuracy, 0.90)
        self.assertTrue(result.meets_target)
        self.assertFalse(result.beats_baseline)
        self.assertEqual(result.trained_model_file_path, self.config.candidate_model_file_path)
        self.assertFalse(Path(self.config.trained_model_file_path).exists())
