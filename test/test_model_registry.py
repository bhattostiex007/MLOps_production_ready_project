import io
import tempfile
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import boto3
import dill
import numpy as np
import pandas as pd
from botocore.stub import Stubber

from demo import main
from us_visa.components.model_evaluation import ModelEvaluation
from us_visa.components.model_pusher import ModelPusher
from us_visa.entity.artifact_entity import (
    ClassificationMetricArtifact, DataIngestionArtifact, DataValidationArtifact, ModelTrainerArtifact,
)
from us_visa.entity.config_entity import ModelEvaluationConfig, ModelPusherConfig
from us_visa.entity.s3_estimator import USvisaEstimator
from us_visa.exception import USvisaException
from us_visa.pipeline.training_pipeline import TrainPipeline
from us_visa.utils.main_utils import save_object


class TestClassifier:
    """Shift the 100 positive predictions by one row per F1 percentage point lost."""

    __test__ = False

    def __init__(self, shift):
        self.shift = shift

    def predict(self, dataframe):
        if list(dataframe.columns) != ["yr_of_estab"]:
            raise ValueError("Expected the original predictors without ID, outcome or engineered columns.")
        return np.roll((dataframe["yr_of_estab"] < 1950).astype(int), self.shift)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = DataIngestionArtifact("unused.csv", str(self.root / "test.csv"))
        pd.DataFrame({
            "case_id": range(200),
            "yr_of_estab": [1900] * 100 + [2000] * 100,
            "case_status": ["Denied"] * 100 + ["Certified"] * 100,
        }).to_csv(self.data.test_file_path, index=False)
        self.path = self.root / "candidate.pkl"
        save_object(str(self.path), TestClassifier(20))
        # A deliberately stale cached F1 must never decide the comparison.
        self.trainer = ModelTrainerArtifact(
            trained_model_file_path=str(self.path),
            metric_artifact=ClassificationMetricArtifact(0.8, 0.01, 0.8, 0.8),
            model_name="TestClassifier", cv_accuracy=0.8, baseline_accuracy=0.5,
            beats_baseline=True, meets_target=True, report_file_path="unused.yaml",
        )
        self.config = ModelEvaluationConfig()
        self.push_config = ModelPusherConfig()
        self.key = {"Bucket": self.config.bucket_name, "Key": "model-registry/model.pkl"}

        client = boto3.session.Session(
            aws_access_key_id="testing", aws_secret_access_key="testing", region_name="ap-south-1",
        ).client("s3")
        self.stub = Stubber(client)
        self.stub.activate()
        self.addCleanup(self.stub.deactivate)
        self.addCleanup(self.stub.assert_no_pending_responses)
        connection = SimpleNamespace(s3_client=client, s3_resource=None)
        mock = patch("us_visa.cloud_storage.aws_storage.S3Client", return_value=connection)
        self.connect = mock.start()
        self.addCleanup(mock.stop)

    def missing(self):
        self.stub.add_client_error("get_object", "NoSuchKey", http_status_code=404, expected_params=self.key)

    def production(self, shift):
        body = io.BytesIO(dill.dumps(TestClassifier(shift)))
        self.stub.add_response("get_object", {"Body": body, "ETag": '"v1"'}, self.key)

    def evaluate(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            return ModelEvaluation(self.config, self.data, self.trainer).initiate_model_evaluation()

    def push(self, decision):
        return ModelPusher(decision, self.push_config).initiate_model_pusher()

    def run_pipeline(self, pipeline, **kwargs):
        validation = DataValidationArtifact(
            True, "Valid", valid_train_file_path=self.data.trained_file_path,
            valid_test_file_path=self.data.test_file_path,
        )
        with patch.object(pipeline, "start_data_ingestion", return_value=self.data), \
                patch.object(pipeline, "start_data_validation", return_value=validation), \
                patch.object(pipeline, "start_data_transformation"), \
                patch.object(pipeline, "start_model_trainer", return_value=self.trainer):
            pipeline.run_pipeline(**kwargs)

    def test_first_publish_uses_exact_key_and_never_removes_local_model(self):
        self.missing()
        expected = {**self.key, "Body": self.path.read_bytes(), "IfNoneMatch": "*"}
        self.stub.add_response("put_object", {}, expected)
        pipeline = TrainPipeline()
        self.run_pipeline(pipeline, publish=True)
        decision = pipeline.model_evaluation_artifact
        self.assertTrue(decision.is_model_accepted)
        self.assertAlmostEqual(decision.trained_model_f1_score, 0.80)
        self.assertIsNone(decision.best_model_f1_score)
        self.assertIsNone(decision.f1_improvement)
        self.assertEqual(pipeline.model_pusher_artifact.s3_model_path, self.key["Key"])
        self.assertTrue(self.path.is_file())

    def test_threshold_is_inclusive_and_upload_checks_production_etag(self):
        self.production(22)
        self.stub.add_response("put_object", {}, {**self.key, "Body": self.path.read_bytes(), "IfMatch": '"v1"'})
        decision = self.evaluate()
        self.assertAlmostEqual(decision.best_model_f1_score, 0.78)
        self.assertAlmostEqual(decision.f1_improvement, 0.02)
        self.assertTrue(decision.is_model_accepted)
        self.push(decision)

    def test_custom_threshold_and_zero_threshold_tie(self):
        self.config.changed_threshold_score = 0.03
        self.production(22)
        self.assertFalse(self.evaluate().is_model_accepted)
        self.config.changed_threshold_score = 0.0
        self.production(20)
        self.assertFalse(self.evaluate().is_model_accepted)

    def test_ties_losses_and_small_gains_never_upload(self):
        for shift in (20, 19, 21):
            with self.subTest(shift=shift):
                self.production(shift)
                pipeline = TrainPipeline()
                self.run_pipeline(pipeline, input_csv_path="cases.csv", publish=True)
                decision = pipeline.model_evaluation_artifact
                self.assertFalse(decision.is_model_accepted)
                self.assertIsNone(pipeline.model_pusher_artifact)
                self.connect.reset_mock()
                with self.assertRaisesRegex(USvisaException, "rejected"):
                    self.push(decision)
                self.connect.assert_not_called()

    def test_permission_and_bucket_errors_stop_the_pipeline(self):
        for code, status in [("AccessDenied", 403), ("NoSuchBucket", 404), ("InternalError", 500)]:
            with self.subTest(code=code):
                self.stub.add_client_error("get_object", code, http_status_code=status, expected_params=self.key)
                pipeline = TrainPipeline()
                with self.assertRaisesRegex(USvisaException, code):
                    self.run_pipeline(pipeline, publish=True)
                self.assertIsNone(pipeline.model_evaluation_artifact)
                self.assertIsNone(pipeline.model_pusher_artifact)

    def test_exact_key_lookup_propagates_access_denied(self):
        estimator = USvisaEstimator(self.key["Bucket"], self.key["Key"])
        self.missing()
        self.assertFalse(estimator.is_model_present(self.key["Key"]))
        self.stub.add_client_error("get_object", "AccessDenied", http_status_code=403, expected_params=self.key)
        with self.assertRaisesRegex(USvisaException, "AccessDenied"):
            estimator.is_model_present(self.key["Key"])

    def test_corrupt_registry_model_does_not_count_as_missing(self):
        self.stub.add_response("get_object", {"Body": io.BytesIO(b"invalid"), "ETag": '"v1"'}, self.key)
        with self.assertRaises(USvisaException):
            self.evaluate()

    def test_upload_errors_are_visible_and_leave_local_model_intact(self):
        for code, status, message in [("AccessDenied", 403, "AccessDenied"), ("PreconditionFailed", 412, "changed")]:
            with self.subTest(code=code):
                self.missing()
                expected = {**self.key, "Body": self.path.read_bytes(), "IfNoneMatch": "*"}
                self.stub.add_client_error("put_object", code, http_status_code=status, expected_params=expected)
                pipeline = TrainPipeline()
                with self.assertRaisesRegex(USvisaException, message):
                    self.run_pipeline(pipeline, publish=True)
                self.assertTrue(pipeline.model_evaluation_artifact.is_model_accepted)
                self.assertIsNone(pipeline.model_pusher_artifact)
                self.assertTrue(self.path.is_file())

    def test_different_destination_or_modified_candidate_blocks_publication(self):
        self.missing()
        decision = self.evaluate()
        with self.assertRaisesRegex(USvisaException, "destination"):
            self.push(replace(decision, s3_model_path="other.pkl"))
        self.path.write_bytes(b"replacement")
        with self.assertRaisesRegex(USvisaException, "changed"):
            self.push(decision)

    def test_offline_runs_and_models_below_baseline_do_not_connect(self):
        pipeline = TrainPipeline()
        self.run_pipeline(pipeline, input_csv_path="test.csv")
        self.run_pipeline(pipeline)
        self.run_pipeline(pipeline, input_csv_path=None)
        self.trainer = replace(self.trainer, beats_baseline=False)
        self.run_pipeline(pipeline, publish=True)
        self.connect.assert_not_called()

    def test_csv_publication_loads_project_env_and_passes_flag(self):
        with patch("demo.load_dotenv") as dotenv, patch.object(TrainPipeline, "run_pipeline") as run, \
                patch("builtins.print"):
            main(["--csv", self.data.test_file_path, "--publish"])
        dotenv.assert_called_once()
        self.assertFalse(dotenv.call_args.kwargs["override"])
        self.assertTrue(run.call_args.kwargs["publish"])
