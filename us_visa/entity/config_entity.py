import os
from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4

from us_visa.constants import *


def _run_timestamp() -> str:
    # A suffix distinguishes concurrent starts even on a low-resolution clock.
    return f"{datetime.now():%m_%d_%Y_%H_%M_%S}_{uuid4().hex[:8]}"


@dataclass
class TrainingPipelineConfig:
    pipeline_name: str = PIPELINE_NAME
    artifact_dir: str = ""
    timestamp: str = field(default_factory=_run_timestamp)

    def __post_init__(self):
        if not self.artifact_dir:
            self.artifact_dir = os.path.join(ARTIFACT_DIR, self.timestamp)


@dataclass
class DataIngestionConfig:
    data_ingestion_dir: str = ""
    feature_store_file_path: str = ""
    training_file_path: str = ""
    testing_file_path: str = ""
    train_test_split_ratio: float = DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO
    collection_name: str = DATA_INGESTION_COLLECTION_NAME
    random_state: int = DATA_INGESTION_RANDOM_STATE
    training_pipeline_config: TrainingPipelineConfig = field(default_factory=TrainingPipelineConfig)
    input_csv_path: str | None = DEFAULT_TRAIN_CSV

    def __post_init__(self):
        if not self.data_ingestion_dir:
            self.data_ingestion_dir = os.path.join(
                self.training_pipeline_config.artifact_dir, DATA_INGESTION_DIR_NAME
            )
        if not self.feature_store_file_path:
            self.feature_store_file_path = os.path.join(
                self.data_ingestion_dir, DATA_INGESTION_FEATURE_STORE_DIR, FILE_NAME
            )
        ingested = os.path.join(self.data_ingestion_dir, DATA_INGESTION_INGESTED_DIR)
        if not self.training_file_path:
            self.training_file_path = os.path.join(ingested, TRAIN_FILE_NAME)
        if not self.testing_file_path:
            self.testing_file_path = os.path.join(ingested, TEST_FILE_NAME)


@dataclass
class DataValidationConfig:
    training_pipeline_config: TrainingPipelineConfig = field(default_factory=TrainingPipelineConfig)
    reference_file_path: str | None = None
    data_validation_dir: str = field(init=False)
    valid_train_file_path: str = field(init=False)
    valid_test_file_path: str = field(init=False)
    invalid_train_file_path: str = field(init=False)
    invalid_test_file_path: str = field(init=False)
    drift_report_file_path: str = field(init=False)

    def __post_init__(self):
        self.data_validation_dir = os.path.join(
            self.training_pipeline_config.artifact_dir, DATA_VALIDATION_DIR_NAME
        )
        valid = os.path.join(self.data_validation_dir, DATA_VALIDATION_VALID_DIR)
        invalid = os.path.join(self.data_validation_dir, DATA_VALIDATION_INVALID_DIR)
        self.valid_train_file_path = os.path.join(valid, TRAIN_FILE_NAME)
        self.valid_test_file_path = os.path.join(valid, TEST_FILE_NAME)
        self.invalid_train_file_path = os.path.join(invalid, TRAIN_FILE_NAME)
        self.invalid_test_file_path = os.path.join(invalid, TEST_FILE_NAME)
        self.drift_report_file_path = os.path.join(
            self.data_validation_dir, DATA_VALIDATION_DRIFT_REPORT_DIR, DATA_VALIDATION_DRIFT_REPORT_FILE_NAME
        )


@dataclass
class DataTransformationConfig:
    training_pipeline_config: TrainingPipelineConfig = field(default_factory=TrainingPipelineConfig)
    reference_year: int = CURRENT_YEAR
    random_state: int = DATA_TRANSFORMATION_RANDOM_STATE
    data_transformation_dir: str = field(init=False)
    transformed_train_file_path: str = field(init=False)
    transformed_test_file_path: str = field(init=False)
    transformed_object_file_path: str = field(init=False)

    def __post_init__(self):
        self.data_transformation_dir = os.path.join(
            self.training_pipeline_config.artifact_dir, DATA_TRANSFORMATION_DIR_NAME
        )
        transformed = os.path.join(self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR)
        self.transformed_train_file_path = os.path.join(transformed, TRAIN_FILE_NAME.replace(".csv", ".npy"))
        self.transformed_test_file_path = os.path.join(transformed, TEST_FILE_NAME.replace(".csv", ".npy"))
        self.transformed_object_file_path = os.path.join(
            self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR, PREPROCSSING_OBJECT_FILE_NAME
        )


@dataclass
class ModelTrainerConfig:
    training_pipeline_config: TrainingPipelineConfig = field(default_factory=TrainingPipelineConfig)
    model_trainer_dir: str = field(init=False)
    trained_model_file_path: str = field(init=False)
    candidate_model_file_path: str = field(init=False)
    report_file_path: str = field(init=False)
    expected_accuracy: float = MODEL_TRAINER_EXPECTED_SCORE
    model_config_file_path: str = MODEL_TRAINER_MODEL_CONFIG_FILE_PATH

    def __post_init__(self):
        self.model_trainer_dir = os.path.join(
            self.training_pipeline_config.artifact_dir, MODEL_TRAINER_DIR_NAME
        )
        self.trained_model_file_path = os.path.join(
            self.model_trainer_dir, MODEL_TRAINER_TRAINED_MODEL_DIR, MODEL_FILE_NAME
        )
        self.candidate_model_file_path = os.path.join(self.model_trainer_dir, "candidate", MODEL_FILE_NAME)
        self.report_file_path = os.path.join(self.model_trainer_dir, "metrics.yaml")


@dataclass
class ModelEvaluationConfig:
    changed_threshold_score: float = MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE
    bucket_name: str = MODEL_BUCKET_NAME
    s3_model_key_path: str = MODEL_REGISTRY_KEY



@dataclass
class ModelPusherConfig:
    bucket_name: str = MODEL_BUCKET_NAME
    s3_model_key_path: str = MODEL_REGISTRY_KEY




@dataclass
class USvisaPredictorConfig:
    model_file_path: str = MODEL_REGISTRY_KEY
    model_bucket_name: str = MODEL_BUCKET_NAME
    model_refresh_seconds: int = 300
    use_s3: bool = False

    def __post_init__(self):
        if not isinstance(self.model_refresh_seconds, int) or self.model_refresh_seconds < 0:
            raise ValueError("model_refresh_seconds must be a non-negative integer.")
