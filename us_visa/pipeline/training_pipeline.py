import sys
from pathlib import Path

from us_visa.components.data_drift import DataDrift
from us_visa.components.data_ingestion import DataIngestion
from us_visa.entity.artifact_entity import DataDriftArtifact, DataIngestionArtifact
from us_visa.entity.config_entity import DataIngestionConfig, DataValidationConfig, TrainingPipelineConfig
from us_visa.exception import USvisaException
from us_visa.logger import logging


class TrainPipeline:
    """Ingest cases and optionally compare them with a prior feature snapshot."""

    def __init__(self):
        self.data_drift_artifact: DataDriftArtifact | None = None

    def start_data_ingestion(self) -> DataIngestionArtifact:
        self.training_pipeline_config = TrainingPipelineConfig()
        self.data_ingestion_config = DataIngestionConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        logging.info("Starting data ingestion in %s", self.data_ingestion_config.data_ingestion_dir)
        return DataIngestion(self.data_ingestion_config).initiate_data_ingestion()

    def run_pipeline(self, *, reference_path: str | Path | None = None) -> DataIngestionArtifact:
        self.data_drift_artifact = None
        try:
            logging.info("Training pipeline started")
            artifact = self.start_data_ingestion()
            logging.info("Data ingestion completed successfully")
            if reference_path is not None:
                config = DataValidationConfig(training_pipeline_config=self.training_pipeline_config)
                self.data_drift_artifact = DataDrift(config).run(
                    reference_path, self.data_ingestion_config.feature_store_file_path
                )
            return artifact
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e
