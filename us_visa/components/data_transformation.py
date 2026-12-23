import sys

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    StandardScaler,
)

from us_visa.constants import SCHEMA_FILE_PATH, TARGET_COLUMN
from us_visa.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from us_visa.entity.config_entity import DataTransformationConfig
from us_visa.entity.estimator import TargetValueMapping
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import read_yaml_file, save_numpy_array_data, save_object


def prepare_features(dataframe: pd.DataFrame, reference_year: int, drop_columns: list[str]) -> pd.DataFrame:
    """Use the training run's reference year each time the saved pipeline is used."""
    features = dataframe.copy()
    if "yr_of_estab" in features:
        features["company_age"] = reference_year - features["yr_of_estab"]
        if (features["company_age"] < 0).any():
            raise ValueError(f"yr_of_estab cannot exceed the model's reference year ({reference_year}).")
    elif "company_age" not in features:
        raise ValueError("Expected yr_of_estab to calculate company_age.")

    # Prediction requests can omit the case identifier and outcome.
    return features.drop(columns=[*drop_columns, TARGET_COLUMN], errors="ignore")


class DataTransformation:
    """Prepare validated visa cases for training and held-out evaluation."""

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_transformation_config: DataTransformationConfig,
        data_validation_artifact: DataValidationArtifact,
    ):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_transformation_config = data_transformation_config
        self.data_validation_artifact = data_validation_artifact
        self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        return pd.read_csv(file_path, dtype={"case_id": "string"})

    def get_data_transformer_object(self) -> Pipeline:
        """Build the same raw-feature preprocessing pipeline for training and prediction."""
        schema = self._schema_config
        ordinal_columns = schema["or_columns"]
        ordinal_categories = [schema["ordinal_categories"][name] for name in ordinal_columns]

        # PowerTransformer already standardizes its output.
        power_columns = schema["transform_columns"]
        scale_columns = [name for name in schema["num_features"] if name not in power_columns]

        feature_engineering = FunctionTransformer(
            prepare_features,
            kw_args={
                "reference_year": self.data_transformation_config.reference_year,
                "drop_columns": schema["drop_columns"],
            },
        )
        one_hot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ordinal_encoder = OrdinalEncoder(
            categories=ordinal_categories,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        column_transformer = ColumnTransformer([
            ("one_hot", one_hot_encoder, schema["oh_columns"]),
            ("ordinal", ordinal_encoder, ordinal_columns),
            ("power", PowerTransformer(method="yeo-johnson"), power_columns),
            ("scale", StandardScaler(), scale_columns),
        ])

        return Pipeline([
            ("feature_engineering", feature_engineering),
            ("preprocessor", column_transformer),
        ])

    @staticmethod
    def balance_training_data(
        features: np.ndarray, target: pd.Series, random_state: int
    ) -> tuple[np.ndarray, pd.Series]:
        """Resample a training split or a single training fold."""
        counts = target.value_counts()
        if len(counts) != 2:
            raise ValueError("Training requires both Certified and Denied cases.")
        if counts.min() == counts.max():
            return features, target
        if counts.min() < 2:
            raise ValueError("SMOTE needs at least two training cases in the minority class.")

        smote = SMOTE(
            sampling_strategy="minority",
            random_state=random_state,
            k_neighbors=min(5, int(counts.min()) - 1),
        )
        sampler = SMOTEENN(smote=smote, random_state=random_state)
        balanced_features, balanced_target = sampler.fit_resample(features, target)
        if balanced_target.nunique() != 2:
            raise ValueError("SMOTEENN removed a training class. Review the training data.")
        return balanced_features, balanced_target

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        """Fit on validated training rows and save each split with its target in the last column."""
        try:
            validation = self.data_validation_artifact
            if not validation.validation_status:
                raise USvisaException(f"Data validation failed. {validation.message}")
            if not validation.valid_train_file_path or not validation.valid_test_file_path:
                raise USvisaException("Data transformation requires both validated CSV paths.")

            train_df = self.read_data(validation.valid_train_file_path)
            test_df = self.read_data(validation.valid_test_file_path)
            target_mapping = TargetValueMapping()
            train_target = target_mapping.encode(train_df.pop(TARGET_COLUMN))
            test_target = target_mapping.encode(test_df.pop(TARGET_COLUMN))

            logging.info("Fitting preprocessing on %d validated training cases", len(train_df))
            preprocessor = self.get_data_transformer_object()
            train_features = preprocessor.fit_transform(train_df)
            test_features = preprocessor.transform(test_df)

            # Keep the original test cases, their order and their labels for evaluation.
            config = self.data_transformation_config
            train_features, train_target = self.balance_training_data(
                train_features, train_target, config.random_state
            )
            train_array = np.column_stack((train_features, train_target))
            test_array = np.column_stack((test_features, test_target))

            save_object(config.transformed_object_file_path, preprocessor)
            save_numpy_array_data(config.transformed_train_file_path, train_array)
            save_numpy_array_data(config.transformed_test_file_path, test_array)
            logging.info("Saved training array %s and test array %s", train_array.shape, test_array.shape)

            return DataTransformationArtifact(
                transformed_object_file_path=config.transformed_object_file_path,
                transformed_train_file_path=config.transformed_train_file_path,
                transformed_test_file_path=config.transformed_test_file_path,
                valid_train_file_path=validation.valid_train_file_path,
                random_state=config.random_state,
            )

        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e
