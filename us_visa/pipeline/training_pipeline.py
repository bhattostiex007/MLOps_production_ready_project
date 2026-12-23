import sys

from us_visa.components.data_ingestion import DataIngestion
from us_visa.components.data_validation import DataValidation
from us_visa.components.data_transformation import DataTransformation
from us_visa.components.model_trainer import ModelTrainer
from us_visa.components.model_evaluation import ModelEvaluation
from us_visa.components.model_pusher import ModelPusher

from us_visa.entity.config_entity import (
    TrainingPipelineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
)
from us_visa.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact,
    ModelPusherArtifact,
)
from us_visa.exception import USvisaException
from us_visa.logger import logging


class TrainPipeline:
    """Run each training stage and pass its output to the next stage."""

    def __init__(self) -> None:
        self._initialize_run()

    def _initialize_run(self) -> None:
        """Give every stage in this run the same artifact directory."""
        self.training_pipeline_config = TrainingPipelineConfig()
        self.data_ingestion_config = DataIngestionConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        self.data_validation_config = DataValidationConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        self.data_transformation_config = DataTransformationConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        self.model_trainer_config = ModelTrainerConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        self.model_evaluation_config = ModelEvaluationConfig()
        self.model_pusher_config = ModelPusherConfig()

        self.data_ingestion_artifact: DataIngestionArtifact | None = None
        self.data_validation_artifact: DataValidationArtifact | None = None
        self.data_transformation_artifact: DataTransformationArtifact | None = None
        self.model_trainer_artifact: ModelTrainerArtifact | None = None
        self.model_evaluation_artifact: ModelEvaluationArtifact | None = None
        self.model_pusher_artifact: ModelPusherArtifact | None = None
        self._ingestion_started = False
        self._validation_started = False
        self._transformation_started = False
        self._training_started = False

    def start_data_ingestion(self, input_csv_path: str | None = None) -> DataIngestionArtifact:
        """Read cases from MongoDB or a CSV and save the training and test splits."""
        try:
            # Reusing this pipeline should never overwrite a previous run.
            if (
                self._ingestion_started or self._validation_started
                or self._transformation_started or self._training_started
                or self.model_evaluation_artifact is not None
            ):
                self._initialize_run()
            self._ingestion_started = True
            self.data_ingestion_config.input_csv_path = input_csv_path

            logging.info("Starting data ingestion in %s", self.data_ingestion_config.data_ingestion_dir)
            data_ingestion = DataIngestion(data_ingestion_config=self.data_ingestion_config)
            self.data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
            logging.info("Data ingestion completed. Saved the training and test splits.")
            return self.data_ingestion_artifact

        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def start_data_validation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        reference_file_path: str | None = None,
    ) -> DataValidationArtifact:
        """Validate the splits and check feature drift against the training or historical data."""
        try:
            if self._validation_started or self._transformation_started or self._training_started:
                self._initialize_run()
            self._validation_started = True
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config.reference_file_path = reference_file_path
            logging.info("Starting data validation in %s", self.data_validation_config.data_validation_dir)
            data_validation = DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=self.data_validation_config,
            )
            self.data_validation_artifact = data_validation.initiate_data_validation()
            logging.info("Data validation completed. %s", self.data_validation_artifact.message)
            return self.data_validation_artifact

        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def start_data_transformation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_artifact: DataValidationArtifact,
    ) -> DataTransformationArtifact:
        """Fit preprocessing on the training data and transform both splits."""
        try:
            if self._transformation_started or self._training_started:
                self._initialize_run()
            self._transformation_started = True
            self.data_validation_artifact = data_validation_artifact
            logging.info("Starting data transformation in %s", self.data_transformation_config.data_transformation_dir)
            data_transformation = DataTransformation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_artifact=data_validation_artifact,
                data_transformation_config=self.data_transformation_config,
            )
            self.data_transformation_artifact = data_transformation.initiate_data_transformation()
            logging.info("Data transformation completed successfully")
            return self.data_transformation_artifact

        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def start_model_trainer(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        """Select a model on training folds and score it on the reserved split."""
        try:
            if self._training_started or self.model_evaluation_artifact is not None:
                self._initialize_run()
            self._training_started = True
            self.data_transformation_artifact = data_transformation_artifact
            logging.info("Starting model training in %s", self.model_trainer_config.model_trainer_dir)
            model_trainer = ModelTrainer(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_config=self.model_trainer_config,
            )
            self.model_trainer_artifact = model_trainer.initiate_model_trainer()
            return self.model_trainer_artifact
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def start_model_evaluation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ) -> ModelEvaluationArtifact:
        """Evaluate the trained model and decide whether to accept it."""
        try:
            self.model_trainer_artifact = model_trainer_artifact
            self.model_evaluation_artifact = None
            self.model_pusher_artifact = None
            model_evaluation = ModelEvaluation(
                model_eval_config=self.model_evaluation_config,
                data_ingestion_artifact=data_ingestion_artifact,
                model_trainer_artifact=model_trainer_artifact,
            )
            self.model_evaluation_artifact = model_evaluation.initiate_model_evaluation()
            return self.model_evaluation_artifact
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def start_model_pusher(
        self, model_evaluation_artifact: ModelEvaluationArtifact
    ) -> ModelPusherArtifact:
        """Publish the accepted model."""
        try:
            self.model_evaluation_artifact = model_evaluation_artifact
            self.model_pusher_artifact = None
            model_pusher = ModelPusher(
                model_evaluation_artifact=model_evaluation_artifact,
                model_pusher_config=self.model_pusher_config,
            )
            self.model_pusher_artifact = model_pusher.initiate_model_pusher()
            return self.model_pusher_artifact
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def run_pipeline(
        self,
        reference_file_path: str | None = None,
        *,
        input_csv_path: str | None = None,
        publish: bool | None = None,
    ) -> DataValidationArtifact:
        """Run all stages for MongoDB. CSV runs stay offline unless publication is requested."""
        try:
            if publish is None:
                publish = input_csv_path is None
            logging.info("Training pipeline started")
            data_ingestion_artifact = self.start_data_ingestion(input_csv_path=input_csv_path)
            data_validation_artifact = self.start_data_validation(
                data_ingestion_artifact=data_ingestion_artifact,
                reference_file_path=reference_file_path,
            )
            if not data_validation_artifact.validation_status:
                raise USvisaException(f"Data validation failed. {data_validation_artifact.message}")

            # Use the validated splits so excluded rows stay out of training and evaluation.
            validated_data = DataIngestionArtifact(
                trained_file_path=data_validation_artifact.valid_train_file_path,
                test_file_path=data_validation_artifact.valid_test_file_path,
            )
            data_transformation_artifact = self.start_data_transformation(
                data_ingestion_artifact=validated_data,
                data_validation_artifact=data_validation_artifact,
            )

            model_trainer_artifact = self.start_model_trainer(
                data_transformation_artifact=data_transformation_artifact,
            )
            if not model_trainer_artifact.beats_baseline:
                logging.warning("Model did not beat the majority baseline. Saved as a candidate for review only.")
                return data_validation_artifact
            if not publish:
                logging.info("Training complete. S3 evaluation and publishing are disabled for this run.")
                return data_validation_artifact

            model_evaluation_artifact = self.start_model_evaluation(
                data_ingestion_artifact=validated_data,
                model_trainer_artifact=model_trainer_artifact,
            )
            if not model_evaluation_artifact.is_model_accepted:
                logging.info("Model rejected. Skipping the model push.")
                return data_validation_artifact

            self.start_model_pusher(model_evaluation_artifact=model_evaluation_artifact)

            logging.info("Training pipeline completed successfully")
            return data_validation_artifact

        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e
