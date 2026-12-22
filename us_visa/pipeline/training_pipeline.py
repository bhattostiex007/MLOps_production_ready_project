import sys

from us_visa.components.data_ingestion import DataIngestion
from us_visa.entity.artifact_entity import DataIngestionArtifact
from us_visa.entity.config_entity import DataIngestionConfig, TrainingPipelineConfig
from us_visa.exception import USvisaException
from us_visa.logger import logging


class TrainPipeline:
    """Run data ingestion and return the paths to the training and test sets."""

    def start_data_ingestion(self) -> DataIngestionArtifact:
        self.training_pipeline_config = TrainingPipelineConfig()
        self.data_ingestion_config = DataIngestionConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        logging.info("Starting data ingestion in %s", self.data_ingestion_config.data_ingestion_dir)
        return DataIngestion(self.data_ingestion_config).initiate_data_ingestion()

    def run_pipeline(self) -> DataIngestionArtifact:
        try:
            logging.info("Training pipeline started")
            artifact = self.start_data_ingestion()
            logging.info("Data ingestion completed successfully")
            return artifact
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e
