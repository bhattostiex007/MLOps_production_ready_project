from dataclasses import dataclass


@dataclass
class DataIngestionArtifact:
    trained_file_path: str
    test_file_path: str


@dataclass
class DataValidationArtifact:
    validation_status: bool
    message: str
    drift_report_file_path: str | None = None
    drift_detected: bool | None = None
    valid_train_file_path: str | None = None
    valid_test_file_path: str | None = None
    invalid_train_file_path: str | None = None
    invalid_test_file_path: str | None = None


@dataclass
class DataTransformationArtifact:
    transformed_object_file_path: str
    transformed_train_file_path: str
    transformed_test_file_path: str
    valid_train_file_path: str
    random_state: int


@dataclass
class ClassificationMetricArtifact:
    accuracy_score: float
    f1_score: float
    precision_score: float
    recall_score: float


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    metric_artifact: ClassificationMetricArtifact
    model_name: str
    cv_accuracy: float
    baseline_accuracy: float
    beats_baseline: bool
    meets_target: bool
    report_file_path: str


@dataclass(frozen=True)
class ModelEvaluationArtifact:
    is_model_accepted: bool
    trained_model_f1_score: float
    best_model_f1_score: float | None
    f1_improvement: float | None
    bucket_name: str
    s3_model_path: str
    trained_model_path: str
    trained_model_sha256: str
    production_etag: str | None


@dataclass
class ModelPusherArtifact:
    bucket_name: str
    s3_model_path: str


