import sys
from dataclasses import asdict

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from us_visa.components.data_transformation import DataTransformation
from us_visa.constants import TARGET_COLUMN
from us_visa.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from us_visa.entity.config_entity import ModelTrainerConfig
from us_visa.entity.estimator import TargetValueMapping, USvisaModel
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import (
    load_numpy_array_data, load_object, read_yaml_file, save_object, write_yaml_file,
)


MODEL_CLASSES = {
    cls.__name__: cls for cls in (
        KNeighborsClassifier, RandomForestClassifier, HistGradientBoostingClassifier,
        CatBoostClassifier, XGBClassifier,
    )
}


class ModelTrainer:
    """Select on validated training rows, then evaluate one fitted model on the test set."""

    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ):
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_config = model_trainer_config
        self.settings = read_yaml_file(model_trainer_config.model_config_file_path)

    def _candidate_grid(self, fold_size: int, can_resample: bool) -> list[dict]:
        """Build the model and sampling choices from model.yaml."""
        sampler = FunctionSampler(
            func=DataTransformation.balance_training_data,
            kw_args={"random_state": self.data_transformation_artifact.random_state},
            validate=False,
        )
        candidates = []
        for name, settings in self.settings["models"].items():
            model_class = MODEL_CLASSES[name]
            sampling = ["passthrough"]
            if can_resample and settings.get("compare_smoteenn", False):
                sampling.append(sampler)

            for params in ParameterGrid(settings.get("grid", {})):
                options = {**settings.get("params", {}), **params}
                model = model_class(**options)
                if isinstance(model, KNeighborsClassifier) and model.n_neighbors > fold_size:
                    continue
                candidates.append({"model": [model], "sampling": sampling})
        if not candidates:
            raise ValueError("No configured model fits the available training fold size.")
        return candidates

    def get_model_object_and_report(self, features: pd.DataFrame, target: pd.Series, preprocessor):
        """Fit a fresh preprocessor and optional sampler in every training fold."""
        cv_settings = self.settings["cross_validation"]
        counts = target.value_counts()
        minority = int(counts.min())
        folds = min(cv_settings["folds"], minority)
        if target.nunique() != 2 or folds < 2:
            raise ValueError("Cross-validation needs at least two cases of each class.")
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cv_settings["random_state"])
        fold_size = len(target) - int(np.ceil(len(target) / folds))
        # SMOTE needs at least two minority examples in each training fold.
        can_resample = counts.max() > minority and minority - int(np.ceil(minority / folds)) >= 2

        # clone removes all statistics learned on the full training split.
        pipeline = Pipeline([
            *clone(preprocessor).steps,
            ("sampling", "passthrough"),
            ("model", "passthrough"),
        ])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=self._candidate_grid(fold_size, can_resample),
            cv=cv,
            scoring="accuracy",
            refit=False,
            error_score="raise",
        )
        search.fit(features, target)

        results = []
        for index, params in enumerate(search.cv_results_["params"]):
            model = params["model"]
            name = type(model).__name__
            settings = self.settings["models"][name]
            keys = list(settings.get("params", {})) + list(settings.get("grid", {}))
            model_params = model.get_params()
            results.append({
                "model": name,
                "parameters": {key: model_params[key] for key in keys},
                "smoteenn": params["sampling"] != "passthrough",
                "cv_accuracy": float(search.cv_results_["mean_test_score"][index]),
                "cv_std": float(search.cv_results_["std_test_score"][index]),
            })

        best = results[search.best_index_]
        logging.info("Selected %s with %.2f%% CV accuracy", best["model"], 100 * best["cv_accuracy"])
        return clone(search.best_params_["model"]), {
            "folds": folds,
            "random_state": cv_settings["random_state"],
            "sampling_random_state": self.data_transformation_artifact.random_state,
            "selected": best.copy(),
            "candidates": results,
        }

    @staticmethod
    def _evaluate(model, test: np.ndarray) -> ClassificationMetricArtifact:
        """Use Denied (1) as the positive class."""
        actual = test[:, -1]
        predicted = model.predict(test[:, :-1])
        return ClassificationMetricArtifact(
            accuracy_score=float(accuracy_score(actual, predicted)),
            f1_score=float(f1_score(actual, predicted, zero_division=0)),
            precision_score=float(precision_score(actual, predicted, zero_division=0)),
            recall_score=float(recall_score(actual, predicted, zero_division=0)),
        )

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            config = self.model_trainer_config
            data = self.data_transformation_artifact
            train = DataTransformation.read_data(data.valid_train_file_path)
            target = TargetValueMapping().encode(train.pop(TARGET_COLUMN))
            preprocessor = load_object(data.transformed_object_file_path)

            with threadpool_limits(limits=2):
                model, report = self.get_model_object_and_report(train, target, preprocessor)
                selected = report["selected"]

                # Full-split artifacts are safe for the final fit after selection.
                if selected["smoteenn"]:
                    balanced = load_numpy_array_data(data.transformed_train_file_path)
                    model.fit(balanced[:, :-1], balanced[:, -1])
                else:
                    model.fit(preprocessor.transform(train), target)

                test = load_numpy_array_data(data.transformed_test_file_path)
                metrics = self._evaluate(model, test)

            majority_class = target.mode().iloc[0]
            baseline = float(np.mean(test[:, -1] == majority_class))
            # Keep the accuracy goal in the report even when a useful model falls short.
            meets_target = metrics.accuracy_score >= config.expected_accuracy
            beats_baseline = metrics.accuracy_score > baseline
            model_path = config.trained_model_file_path if beats_baseline else config.candidate_model_file_path
            save_object(model_path, USvisaModel(preprocessor, model))

            report.update({
                "training_rows": len(train),
                "test_rows": len(test),
                "test_metrics": asdict(metrics),
                "positive_class": "Denied",
                "baseline_accuracy": baseline,
                "beats_baseline": beats_baseline,
                "expected_accuracy": config.expected_accuracy,
                "meets_target": meets_target,
                "model_path": model_path,
            })
            write_yaml_file(config.report_file_path, report)
            logging.info(
                "Test accuracy %.2f%%. Majority baseline %.2f%%.", metrics.accuracy_score * 100, baseline * 100
            )
            return ModelTrainerArtifact(
                trained_model_file_path=model_path,
                metric_artifact=metrics,
                model_name=selected["model"],
                cv_accuracy=selected["cv_accuracy"],
                baseline_accuracy=baseline,
                beats_baseline=beats_baseline,
                meets_target=meets_target,
                report_file_path=config.report_file_path,
            )
        except USvisaException:
            raise
        except Exception as e:
            raise USvisaException(e, sys) from e
