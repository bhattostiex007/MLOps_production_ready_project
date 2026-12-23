import sys

from us_visa.entity.artifact_entity import ModelEvaluationArtifact, ModelPusherArtifact
from us_visa.entity.config_entity import ModelPusherConfig
from us_visa.entity.s3_estimator import USvisaEstimator
from us_visa.exception import USvisaException
from us_visa.logger import logging


class ModelPusher:
    """Publish the exact model approved for this registry location."""

    def __init__(
        self,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
    ):
        self.model_evaluation_artifact = model_evaluation_artifact
        self.model_pusher_config = model_pusher_config

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        evaluation = self.model_evaluation_artifact
        config = self.model_pusher_config
        if not evaluation.is_model_accepted:
            raise USvisaException("Cannot publish a rejected model.")
        if config.bucket_name != evaluation.bucket_name or config.s3_model_key_path != evaluation.s3_model_path:
            raise USvisaException("The upload destination differs from the evaluated registry.")

        try:
            estimator = USvisaEstimator(bucket_name=config.bucket_name, model_path=config.s3_model_key_path)
            estimator.save_model(
                from_file=evaluation.trained_model_path,
                expected_sha256=evaluation.trained_model_sha256,
                expected_etag=evaluation.production_etag,
            )
            logging.info("Published the accepted model to s3://%s/%s", config.bucket_name, config.s3_model_key_path)
            return ModelPusherArtifact(bucket_name=config.bucket_name, s3_model_path=config.s3_model_key_path)
        except USvisaException:
            raise
        except Exception as error:
            raise USvisaException(error, sys) from error
