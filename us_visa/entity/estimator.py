import sys

import numpy as np
from pandas import DataFrame, Series
from sklearn.pipeline import Pipeline

from us_visa.exception import USvisaException
from us_visa.logger import logging


class TargetValueMapping:
    """Keep the same class labels for training, evaluation and prediction."""

    def __init__(self):
        self.Certified = 0
        self.Denied = 1

    def _asdict(self) -> dict[str, int]:
        return {"Certified": self.Certified, "Denied": self.Denied}

    def reverse_mapping(self) -> dict[int, str]:
        return {code: label for label, code in self._asdict().items()}

    def encode(self, target: Series) -> Series:
        encoded = target.map(self._asdict())
        if encoded.isna().any():
            raise ValueError("Invalid case_status. Expected Certified or Denied.")
        return encoded.astype(int)


class USvisaModel:
    """Predict visa outcomes from raw case features using the saved preprocessor."""

    def __init__(self, preprocessing_object: Pipeline, trained_model_object: object):
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object

    def predict(self, dataframe: DataFrame) -> np.ndarray:
        try:
            logging.info("USvisaModel is predicting %d cases", len(dataframe))
            transformed_features = self.preprocessing_object.transform(dataframe)
            return self.trained_model_object.predict(transformed_features)
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e

    def __repr__(self) -> str:
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self) -> str:
        return self.__repr__()
