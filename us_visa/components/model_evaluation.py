import sys
from hashlib import sha256
from math import isclose
from pathlib import Path

import dill
import pandas as pd
from sklearn.metrics import f1_score

from us_visa.constants import TARGET_COLUMN
from us_visa.entity.artifact_entity import DataIngestionArtifact, ModelEvaluationArtifact, ModelTrainerArtifact
from us_visa.entity.config_entity import ModelEvaluationConfig
from us_visa.entity.estimator import TargetValueMapping
from us_visa.entity.s3_estimator import USvisaEstimator
from us_visa.exception import USvisaException
from us_visa.logger import logging


class ModelEvaluation:
    """Score the candidate and the registry model on the same validated test cases."""

    def __init__(
        self,
        model_eval_config: ModelEvaluationConfig,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ):
        self.model_eval_config = model_eval_config
        self.data_ingestion_artifact = data_ingestion_artifact
        self.model_trainer_artifact = model_trainer_artifact

    def get_best_model(self) -> USvisaEstimator | None:
        config = self.model_eval_config
        estimator = USvisaEstimator(bucket_name=config.bucket_name, model_path=config.s3_model_key_path)
        return estimator if estimator.load_if_present() else None

    def evaluate_model(self) -> ModelEvaluationArtifact:
        config = self.model_eval_config
        threshold = config.changed_threshold_score
        if not 0 <= threshold <= 1:
            raise ValueError("The F1 improvement threshold must be between 0 and 1.")

        test = pd.read_csv(self.data_ingestion_artifact.test_file_path)
        if test.empty:
            raise ValueError("Model evaluation requires validated test cases.")
        target = TargetValueMapping().encode(test.pop(TARGET_COLUMN))
        features = test.drop(columns=["case_id"], errors="ignore")

        # Each saved model applies its own fitted preprocessing to the same raw features.
        trainer = self.model_trainer_artifact
        content = Path(trainer.trained_model_file_path).read_bytes()
        candidate = dill.loads(content)
        candidate_f1 = float(f1_score(target, candidate.predict(features), zero_division=0))

        production = self.get_best_model()
        production_f1 = None
        improvement = None
        accepted = trainer.beats_baseline
        if production is not None:
            production_f1 = float(f1_score(target, production.predict(features), zero_division=0))
            improvement = candidate_f1 - production_f1
            # Allow an exact threshold gain despite floating point subtraction. Reject ties.
            meets_threshold = improvement >= threshold or isclose(improvement, threshold, rel_tol=0, abs_tol=1e-12)
            accepted = accepted and improvement > 0 and meets_threshold

        return ModelEvaluationArtifact(
            is_model_accepted=accepted,
            trained_model_f1_score=candidate_f1,
            best_model_f1_score=production_f1,
            f1_improvement=improvement,
            bucket_name=config.bucket_name,
            s3_model_path=config.s3_model_key_path,
            trained_model_path=trainer.trained_model_file_path,
            trained_model_sha256=sha256(content).hexdigest(),
            production_etag=production.etag if production is not None else None,
        )

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            result = self.evaluate_model()
            logging.info(
                "Denied F1: candidate %.4f, production %s, improvement %s, accepted %s",
                result.trained_model_f1_score, result.best_model_f1_score,
                result.f1_improvement, result.is_model_accepted,
            )
            return result
        except USvisaException:
            raise
        except Exception as error:
            raise USvisaException(error, sys) from error
