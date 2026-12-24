import os
import sys
from dataclasses import dataclass, fields
from datetime import date
from math import isfinite
from numbers import Real
from pathlib import Path
from threading import Lock
from time import monotonic

import numpy as np
from pandas import DataFrame

from us_visa.constants import (
    ARTIFACT_DIR, MODEL_FILE_NAME, MODEL_TRAINER_DIR_NAME, MODEL_TRAINER_TRAINED_MODEL_DIR,
    PROJECT_ROOT, TARGET_COLUMN,
)
from us_visa.entity.config_entity import USvisaPredictorConfig
from us_visa.entity.estimator import TargetValueMapping, USvisaModel
from us_visa.entity.s3_estimator import USvisaEstimator
from us_visa.exception import USvisaException
from us_visa.utils.main_utils import load_object


def _number(value, field: str) -> float:
    """Accept numbers and numeric form fields, excluding booleans and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError(f"{field} must be a finite number.")
    try:
        number = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{field} must be a finite number.") from error
    if not isfinite(number):
        raise ValueError(f"{field} must be a finite number.")
    return number


def _whole_number(value, field: str) -> int:
    number = _number(value, field)
    if number < 0 or not number.is_integer():
        raise ValueError(f"{field} must be a non-negative whole number.")
    return int(number)


@dataclass
class USvisaData:
    """One case. Prefer the establishment year so the saved model can calculate age."""

    continent: str
    education_of_employee: str
    has_job_experience: str
    requires_job_training: str
    no_of_employees: int
    region_of_employment: str
    prevailing_wage: float
    unit_of_wage: str
    full_time_position: str
    company_age: int | None = None
    yr_of_estab: int | None = None

    def __post_init__(self):
        flags = ("has_job_experience", "requires_job_training", "full_time_position")
        for name in ("continent", "education_of_employee", "region_of_employment", "unit_of_wage", *flags):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty text.")
            setattr(self, name, value.strip())

        for name in flags:
            flag = getattr(self, name).upper()
            if flag not in {"Y", "N"}:
                raise ValueError(f"{name} must be Y or N.")
            setattr(self, name, flag)

        self.unit_of_wage = self.unit_of_wage.title()
        if self.unit_of_wage not in {"Hour", "Week", "Month", "Year"}:
            raise ValueError("unit_of_wage must be Hour, Week, Month or Year.")

        self.no_of_employees = _whole_number(self.no_of_employees, "no_of_employees")
        self.prevailing_wage = _number(self.prevailing_wage, "prevailing_wage")
        if self.prevailing_wage <= 0:
            raise ValueError("prevailing_wage must be positive.")

        if (self.yr_of_estab is None) == (self.company_age is None):
            raise ValueError("Provide exactly one of yr_of_estab or company_age.")
        if self.yr_of_estab is not None:
            self.yr_of_estab = _whole_number(self.yr_of_estab, "yr_of_estab")
            if not 1 <= self.yr_of_estab <= date.today().year:
                raise ValueError("yr_of_estab must be a positive year no later than the current year.")
        else:
            self.company_age = _whole_number(self.company_age, "company_age")

    def _features(self) -> dict:
        return {key: value for key, value in vars(self).items() if value is not None}

    def get_usvisa_data_as_dict(self) -> dict:
        return {name: [value] for name, value in self._features().items()}

    def get_usvisa_input_data_frame(self) -> DataFrame:
        return DataFrame(self.get_usvisa_data_as_dict())

    @classmethod
    def validate_dataframe(cls, dataframe: DataFrame) -> DataFrame:
        """Apply the same rules to every row before a model is requested."""
        if not isinstance(dataframe, DataFrame) or dataframe.empty:
            raise ValueError("Prediction requires a non-empty DataFrame.")
        if not dataframe.columns.is_unique:
            raise ValueError("Prediction input contains duplicate column names.")

        features = dataframe.drop(columns=["case_id", TARGET_COLUMN], errors="ignore")
        names = {field.name for field in fields(cls)}
        age_fields = {"yr_of_estab", "company_age"}
        missing = names - age_fields - set(features.columns)
        extra = set(features.columns) - names
        if missing:
            raise ValueError(f"Missing prediction columns: {sorted(missing)}")
        if extra:
            raise ValueError(f"Unexpected prediction columns: {sorted(extra, key=str)}")
        if len(age_fields.intersection(features.columns)) != 1:
            raise ValueError("Provide exactly one of yr_of_estab or company_age.")

        rows = []
        for position, record in enumerate(features.to_dict(orient="records"), start=1):
            try:
                rows.append(cls(**record)._features())
            except ValueError as error:
                raise ValueError(f"Row {position}: {error}") from error
        return DataFrame(rows, index=dataframe.index)


def load_local_model() -> USvisaModel:
    """Load a trusted override or the last successful local fit. Exclude candidates."""
    override = os.getenv("US_VISA_MODEL_FILE")
    if override:
        path = Path(override)
    else:
        pattern = f"*/{MODEL_TRAINER_DIR_NAME}/{MODEL_TRAINER_TRAINED_MODEL_DIR}/{MODEL_FILE_NAME}"
        models = (file for file in (PROJECT_ROOT / ARTIFACT_DIR).glob(pattern) if file.is_file())
        path = max(models, key=lambda file: file.stat().st_mtime_ns, default=None)
    if path is None or not path.is_file():
        raise ValueError("No local model found. Run python demo.py or set US_VISA_MODEL_FILE to a trusted model.")
    model = load_object(str(path))
    if not callable(getattr(model, "predict", None)):
        raise ValueError("The local model must have a predict method. Check US_VISA_MODEL_FILE.")
    return model


class USvisaClassifier:
    """Use local models by default. Registry clients can explicitly request S3."""

    def __init__(self, prediction_pipeline_config: USvisaPredictorConfig | None = None,
                 *, snapshot: USvisaModel | None = None):
        self.prediction_pipeline_config = prediction_pipeline_config or USvisaPredictorConfig()
        self._snapshot = snapshot
        self._estimator: USvisaEstimator | None = None
        self._refresh_at = 0.0
        self._lock = Lock()

    @classmethod
    def from_environment(cls) -> "USvisaClassifier":
        """Pin a local model when starting the web app or the CSV command."""
        return cls(snapshot=load_local_model())

    def _get_estimator(self, refresh: bool = False) -> USvisaModel | USvisaEstimator:
        config = self.prediction_pipeline_config
        with self._lock:
            if self._snapshot is not None:
                return self._snapshot
            if not config.use_s3:
                self._snapshot = load_local_model()
                return self._snapshot
            if self._estimator is None:
                self._estimator = USvisaEstimator(
                    bucket_name=config.model_bucket_name,
                    model_path=config.model_file_path,
                )
            if refresh or monotonic() >= self._refresh_at:
                # Retry on the next request if checking or loading a replacement fails.
                self._refresh_at = 0.0
                self._estimator.refresh_model()
                self._refresh_at = monotonic() + config.model_refresh_seconds
            return self._estimator

    def refresh_model(self) -> None:
        """Check the registry immediately after a deployment."""
        if self._snapshot is not None or not self.prediction_pipeline_config.use_s3:
            raise ValueError("A pinned model is replaced by deploying a new snapshot.")
        self._get_estimator(refresh=True)

    def predict_codes(self, dataframe: DataFrame) -> np.ndarray:
        """Return one numeric code per row for callers that need the original model output."""
        features = USvisaData.validate_dataframe(dataframe)
        try:
            model = self._get_estimator()
            codes = np.asarray(model.predict(features))
            if codes.shape != (len(features),):
                raise USvisaException("The model must return exactly one prediction per row.")
            return codes
        except USvisaException:
            raise
        except Exception as error:
            raise USvisaException(error, sys) from error

    def predict_batch(self, dataframe: DataFrame) -> list[str]:
        """Return labels in input order, including for a one-row batch."""
        codes = self.predict_codes(dataframe)
        labels = TargetValueMapping().reverse_mapping()
        try:
            return [labels[code] for code in codes]
        except (KeyError, TypeError) as error:
            raise USvisaException("The model returned an unknown case status code.") from error

    def predict(self, dataframe: DataFrame) -> str | list[str]:
        """Return one label for a single case or a list of labels for multiple cases."""
        labels = self.predict_batch(dataframe)
        return labels[0] if len(labels) == 1 else labels
