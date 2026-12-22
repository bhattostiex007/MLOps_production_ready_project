import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from pandas import DataFrame
from pandas.api import types

from us_visa.constants import SCHEMA_FILE_PATH, TARGET_COLUMN
from us_visa.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from us_visa.entity.config_entity import DataValidationConfig
from us_visa.entity.estimator import TargetValueMapping
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:
    """Validate ingested splits and compare their raw predictors with Evidently."""

    def __init__(
        self, data_ingestion_artifact: DataIngestionArtifact, data_validation_config: DataValidationConfig
    ):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_config = data_validation_config
        schema = read_yaml_file(SCHEMA_FILE_PATH)
        self.column_types = {name: kind for entry in schema["columns"] for name, kind in entry.items()}
        self.numerical = schema["numerical_columns"]
        self.categorical = schema["categorical_columns"]
        groups = self.numerical + self.categorical
        if len(self.column_types) != len(schema["columns"]) or sorted(groups) != sorted(self.column_types):
            raise USvisaException("Each schema column must appear exactly once in the column groups.")
        if any(self.column_types[c] not in ("int", "float") for c in self.numerical) or any(
            self.column_types[c] != "category" for c in self.categorical
        ):
            raise USvisaException("The schema's column types and numerical/categorical groups disagree.")

    def validate_number_of_columns(self, dataframe: DataFrame) -> bool:
        return len(dataframe.columns) == len(self.column_types)

    def is_column_exist(self, df: DataFrame) -> bool:
        return self.column_types.keys() <= set(df.columns)

    @staticmethod
    def read_data(file_path: str) -> DataFrame:
        try:
            # Preserve leading zeros in case IDs when validating an exported CSV.
            return pd.read_csv(file_path, dtype={"case_id": "string"}, skip_blank_lines=False)
        except pd.errors.EmptyDataError:
            return DataFrame()
        except Exception as e:
            raise USvisaException(e, sys) from e

    def _schema_errors(self, frame: DataFrame, split: str) -> list[str]:
        if frame.empty:
            return [f"{split} is empty."]

        errors = []
        if not self.is_column_exist(frame) or not self.validate_number_of_columns(frame):
            missing = sorted(self.column_types.keys() - set(frame.columns))
            extra = sorted(set(frame.columns) - self.column_types.keys())
            if missing:
                errors.append(f"{split} missing columns {missing}.")
            if extra:
                errors.append(f"{split} unexpected columns {extra}.")
            if not frame.columns.is_unique:
                errors.append(f"{split} has duplicate column names.")
            return errors

        for name, kind in self.column_types.items():
            values = frame[name]
            missing = values.isna()
            if types.is_object_dtype(values) or types.is_string_dtype(values.dtype):
                missing |= values.astype("string").str.strip().eq("").fillna(False)
            if missing.any():
                errors.append(f"{split}.{name} has {missing.sum()} missing values.")
                continue

            if kind == "category":
                if not types.is_string_dtype(values) and not isinstance(values.dtype, pd.CategoricalDtype):
                    errors.append(f"{split}.{name} must be categorical text.")
            elif types.is_bool_dtype(values) or not types.is_numeric_dtype(values):
                errors.append(f"{split}.{name} must be numeric ({kind}).")
            elif not np.isfinite(values).all():
                errors.append(f"{split}.{name} contains non-finite values.")
            elif kind == "int" and not types.is_integer_dtype(values):
                errors.append(f"{split}.{name} must contain integers.")

        if not frame["case_id"].is_unique:
            errors.append(f"{split} contains duplicate case IDs.")
        outcomes = frame[TARGET_COLUMN].dropna()
        if not outcomes.isin(TargetValueMapping()._asdict()).all():
            errors.append(f"{split}.{TARGET_COLUMN} must be Certified or Denied.")
        return errors

    @staticmethod
    def _write_csv(frame: DataFrame, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    def _partition(self, frame: DataFrame, split: str, invalid_path: str) -> tuple[DataFrame, int]:
        """Keep the original ingestion files intact and isolate negative employee counts."""
        invalid = frame["no_of_employees"] < 0
        count = int(invalid.sum())
        if count:
            self._write_csv(frame.loc[invalid], invalid_path)
            logging.warning("%s rows with negative employee counts in %s. Saved to %s", count, split, invalid_path)
        return frame.loc[~invalid], count

    def detect_dataset_drift(self, reference_df: DataFrame, current_df: DataFrame) -> bool:
        """Compare only input features. Never send case IDs or outcomes to Evidently."""
        try:
            features = [name for name in self.column_types if name not in ("case_id", TARGET_COLUMN)]
            numerical = [name for name in features if name in self.numerical]
            categorical = [name for name in features if name in self.categorical]
            mapping = ColumnMapping(
                target=None, numerical_features=numerical, categorical_features=categorical
            )
            report = Report(metrics=[DataDriftPreset()])
            report.run(
                reference_data=reference_df[features].copy(),
                current_data=current_df[features].copy(),
                column_mapping=mapping,
            )
            # Keep the existing YAML summary keys while using the supported Report API in 0.2.8.
            result = json.loads(report.json())
            tables = {metric["metric"]: metric["result"] for metric in result["metrics"]}
            summary = tables["DatasetDriftMetric"]
            metrics = {
                "n_features": summary["number_of_columns"],
                "n_drifted_features": summary["number_of_drifted_columns"],
                "share_drifted_features": summary["share_of_drifted_columns"],
                "dataset_drift": summary["dataset_drift"],
                **tables["DataDriftTable"]["drift_by_columns"],
            }
            config = self.data_validation_config
            comparison = "historical_vs_current" if config.reference_file_path else "train_vs_test"
            data = {
                "comparison": comparison,
                "reference_rows": len(reference_df),
                "current_rows": len(current_df),
                "num_feature_names": numerical,
                "cat_feature_names": categorical,
                "options": {"drift_share": summary["drift_share"]},
                "metrics": metrics,
            }
            write_yaml_file(
                file_path=config.drift_report_file_path,
                content={"data_drift": {"name": "data_drift", "datetime": result["timestamp"], "data": data}},
            )
            logging.info(
                "%s: %d/%d features drifted. Report saved to %s",
                comparison, metrics["n_drifted_features"], metrics["n_features"], config.drift_report_file_path,
            )
            return metrics["dataset_drift"]
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def initiate_data_validation(self) -> DataValidationArtifact:
        """Return a failed artifact for data issues and raise on processing or I/O failures."""
        try:
            config = self.data_validation_config
            train = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test = self.read_data(self.data_ingestion_artifact.test_file_path)
            errors = self._schema_errors(train, "Train") + self._schema_errors(test, "Test")
            if not errors and train["case_id"].isin(test["case_id"]).any():
                errors.append("Train and test share case IDs.")

            reference = None
            if config.reference_file_path:
                reference = self.read_data(config.reference_file_path)
                errors.extend(self._schema_errors(reference, "Reference"))
            if errors:
                return DataValidationArtifact(validation_status=False, message=" ".join(errors))

            train, rejected_train = self._partition(train, "Train", config.invalid_train_file_path)
            test, rejected_test = self._partition(test, "Test", config.invalid_test_file_path)
            artifact = DataValidationArtifact(
                validation_status=False,
                message="",
                invalid_train_file_path=config.invalid_train_file_path if rejected_train else None,
                invalid_test_file_path=config.invalid_test_file_path if rejected_test else None,
            )
            empty_splits = [name for name, frame in (("train", train), ("test", test)) if frame.empty]
            if empty_splits:
                artifact.message = (
                    f"No usable rows remain in {' and '.join(empty_splits)} after excluding negative employee counts."
                )
                return artifact

            if train[TARGET_COLUMN].nunique() < 2:
                artifact.message = "Training requires both Certified and Denied cases after validation."
                return artifact

            if reference is None:
                reference, current = train, test
            else:
                negative = reference["no_of_employees"] < 0
                if negative.any():
                    logging.warning(
                        "Excluding %d negative employee counts from the historical reference.", negative.sum()
                    )
                reference = reference.loc[~negative]
                if reference.empty:
                    artifact.message = "No usable rows remain in the historical reference."
                    return artifact
                current = pd.concat([train, test], ignore_index=True)

            artifact.drift_detected = self.detect_dataset_drift(reference, current)
            artifact.drift_report_file_path = config.drift_report_file_path
            if artifact.drift_detected:
                artifact.message = f"Dataset drift detected. Review {config.drift_report_file_path}."
                return artifact

            self._write_csv(train, config.valid_train_file_path)
            self._write_csv(test, config.valid_test_file_path)
            artifact.valid_train_file_path = config.valid_train_file_path
            artifact.valid_test_file_path = config.valid_test_file_path
            artifact.validation_status = True
            artifact.message = (
                f"No dataset drift detected. Accepted {len(train)} training and {len(test)} test rows. "
                f"Set aside {rejected_train + rejected_test} rows with negative employee counts."
            )
            return artifact
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e
