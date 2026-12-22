import sys
from pathlib import Path

from pandas import DataFrame, read_csv, to_numeric
from sklearn.model_selection import train_test_split

from us_visa.constants import TARGET_COLUMN
from us_visa.data_access.usvisa_data import USvisaData
from us_visa.entity.artifact_entity import DataIngestionArtifact
from us_visa.entity.config_entity import DataIngestionConfig
from us_visa.exception import USvisaException
from us_visa.logger import logging


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig | None = None):
        self.data_ingestion_config = data_ingestion_config or DataIngestionConfig()

    @staticmethod
    def _write_csv(data: DataFrame, file_path: str) -> None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
        logging.info("Saved %d rows to %s", len(data), path)

    def export_data_into_feature_store(self) -> DataFrame:
        """Export a snapshot and keep questionable employee counts for review."""
        config = self.data_ingestion_config
        try:
            if config.input_csv_path is not None:
                logging.info("Reading local CSV %s", config.input_csv_path)
                dataframe = read_csv(
                    config.input_csv_path, dtype={"case_id": "string"}, na_values=["na"], skip_blank_lines=False
                )
                if dataframe.empty:
                    raise ValueError(f"No records in CSV {config.input_csv_path}")
            else:
                dataframe = USvisaData().export_collection_as_dataframe(
                    collection_name=config.collection_name
                )
                if dataframe.empty:
                    raise ValueError(f"No records returned from collection {config.collection_name}")

            if "no_of_employees" in dataframe:
                employees = to_numeric(dataframe["no_of_employees"], errors="coerce")
                negative_count = int(employees.lt(0).sum())
                if negative_count:
                    logging.warning(
                        "Found %d negative employee counts. Retaining all rows for validation.",
                        negative_count,
                    )

            self._write_csv(dataframe, config.feature_store_file_path)
            return dataframe
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def split_data_as_train_test(self, dataframe: DataFrame) -> None:
        """Create a repeatable, stratified split with one row per case."""
        config = self.data_ingestion_config
        try:
            missing = {"case_id", TARGET_COLUMN}.difference(dataframe.columns)
            if missing:
                raise ValueError(f"Missing split columns: {sorted(missing)}")
            if dataframe["case_id"].isna().any() or not dataframe["case_id"].is_unique:
                raise ValueError("Each row must have a unique, non-null case_id to prevent split overlap.")
            if dataframe[TARGET_COLUMN].isna().any():
                raise ValueError(f"Cannot stratify rows with missing {TARGET_COLUMN}.")

            # MongoDB can return the same cases in a different order on each run.
            ordered = dataframe.sort_values("case_id")
            train_set, test_set = train_test_split(
                ordered,
                test_size=config.train_test_split_ratio,
                random_state=config.random_state,
                stratify=ordered[TARGET_COLUMN],
            )
            self._write_csv(train_set, config.training_file_path)
            self._write_csv(test_set, config.testing_file_path)
        except Exception as e:
            raise USvisaException(e, sys) from e

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """Return both paths only after the snapshot and splits have been written."""
        dataframe = self.export_data_into_feature_store()
        self.split_data_as_train_test(dataframe)
        return DataIngestionArtifact(
            trained_file_path=self.data_ingestion_config.training_file_path,
            test_file_path=self.data_ingestion_config.testing_file_path,
        )
