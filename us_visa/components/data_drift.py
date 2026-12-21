"""Compare two local visa feature snapshots using Evidently."""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from us_visa.constants import DRIFT_CATEGORICAL_COLUMNS, DRIFT_NUMERICAL_COLUMNS
from us_visa.entity.artifact_entity import DataDriftArtifact
from us_visa.entity.config_entity import DataValidationConfig
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import write_yaml_file


FEATURES = DRIFT_NUMERICAL_COLUMNS + DRIFT_CATEGORICAL_COLUMNS


def _read_features(path: Path) -> pd.DataFrame:
    # Select only model inputs. A current batch may have no labels yet.
    frame = pd.read_csv(path, usecols=lambda column: column in FEATURES, na_values=["na"])
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing drift features: {missing}")
    if frame.empty:
        raise ValueError(f"{path} has no rows to compare.")

    for column in FEATURES:
        if frame[column].isna().all():
            raise ValueError(f"{path} has no observations for {column}.")
    for column in DRIFT_NUMERICAL_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce")
        if not np.isfinite(values[frame[column].notna()]).all():
            raise ValueError(f"{path} has invalid numeric values in {column}.")
        frame[column] = values
    return frame.loc[:, list(FEATURES)]


def _compare(reference: pd.DataFrame, current: pd.DataFrame, threshold: float):
    # Keep ingestion independent of the reporting stack and run reports locally.
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=list(DRIFT_NUMERICAL_COLUMNS),
        categorical_columns=list(DRIFT_CATEGORICAL_COLUMNS),
    )
    report = Report([DataDriftPreset(drift_share=threshold)], include_tests=True)
    return report.run(
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
        current_data=Dataset.from_pandas(current, data_definition=definition),
    )


def _column_results(snapshot) -> dict:
    columns = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if "column" not in config:
            continue
        column = config["column"]
        score = float(metric["value"])
        # A p-value and a distance have opposite decision rules. Use Evidently's verdict.
        tests = snapshot.metric_results[metric["id"]].tests
        statuses = [test.status.value for test in tests]
        if statuses not in (["SUCCESS"], ["FAIL"]) or not math.isfinite(score):
            raise ValueError(f"Evidently returned an inconclusive result for {column}.")
        columns[column] = {
            "method": config["method"],
            "threshold": float(config["threshold"]),
            "score": score,
            "drift_detected": statuses == ["FAIL"],
        }
    if set(columns) != set(FEATURES):
        raise ValueError("Evidently did not evaluate all configured features.")
    return columns


class DataDrift:
    """Write a diagnostic report without making a data validation decision."""

    def __init__(self, config: DataValidationConfig | None = None):
        self.config = config or DataValidationConfig()

    def run(self, reference_path: str | Path, current_path: str | Path) -> DataDriftArtifact:
        try:
            reference = _read_features(Path(reference_path))
            current = _read_features(Path(current_path))
            threshold = self.config.drift_share_threshold
            snapshot = _compare(reference, current, threshold)
            columns = _column_results(snapshot)
            drifted = tuple(name for name in FEATURES if columns[name]["drift_detected"])
            share = len(drifted) / len(FEATURES)
            summary = {
                "reference": {"file": str(reference_path), "rows": len(reference)},
                "current": {"file": str(current_path), "rows": len(current)},
                "dataset_drift": share >= threshold,
                "drift_share_threshold": threshold,
                "drift_share": share,
                "number_of_columns": len(columns),
                "number_of_drifted_columns": len(drifted),
                "drifted_columns": list(drifted),
                "columns": columns,
            }
            yaml_path = Path(self.config.drift_report_file_path)
            html_path = yaml_path.with_suffix(".html")
            yaml_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot.save_html(str(html_path))
            write_yaml_file(str(yaml_path), summary)
            logging.info("Drift detected in %d of %d features", len(drifted), len(columns))
            return DataDriftArtifact(
                drift_detected=summary["dataset_drift"],
                drifted_columns=drifted,
                drift_share=share,
                drift_report_file_path=str(yaml_path),
                html_report_file_path=str(html_path),
            )
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e) from e
