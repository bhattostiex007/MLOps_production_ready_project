import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import boto3
import dill
import numpy as np
import pandas as pd
from botocore.stub import Stubber

import predict_csv
from us_visa.entity.config_entity import USvisaPredictorConfig
from us_visa.exception import USvisaException
from us_visa.pipeline.prediction_pipeline import USvisaClassifier, USvisaData


def sample_case(**changes):
    case = {
        "continent": "Asia",
        "education_of_employee": "Master's",
        "has_job_experience": "Y",
        "requires_job_training": "N",
        "no_of_employees": 500,
        "region_of_employment": "West",
        "prevailing_wage": 72125.50,
        "unit_of_wage": "Year",
        "full_time_position": "Y",
        "yr_of_estab": 2005,
    }
    return {**case, **changes}


class SampleModel:
    """A small predictable model for checking S3 reads, labels and row order."""

    def __init__(self, invert=False):
        self.invert = invert

    def predict(self, dataframe):
        if "case_status" in dataframe or "case_id" in dataframe:
            raise AssertionError("Unexpected ID or target in model input.")
        codes = dataframe["has_job_experience"].eq("N").to_numpy(dtype=int)
        return 1 - codes if self.invert else codes


class PredictionInputTests(unittest.TestCase):
    def test_default_uses_newest_local_fit_and_never_consults_s3(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"US_VISA_MODEL_FILE": ""}), \
                patch("us_visa.pipeline.prediction_pipeline.PROJECT_ROOT", Path(tmp)), \
                patch("us_visa.pipeline.prediction_pipeline.USvisaEstimator") as registry:
            case = pd.DataFrame([sample_case()])
            for run, folder, timestamp, invert in (
                ("first", "trained_model", 100, False),
                ("second", "trained_model", 200, True),
                ("third", "candidate", 300, False),
            ):
                path = Path(tmp) / "artifact" / run / "model_trainer" / folder / "model.pkl"
                path.parent.mkdir(parents=True)
                path.write_bytes(dill.dumps(SampleModel(invert)))
                os.utime(path, (timestamp, timestamp))
            self.assertEqual(USvisaClassifier.from_environment().predict(case), "Denied")
            self.assertEqual(USvisaClassifier().predict(case), "Denied")
            registry.assert_not_called()

    def test_missing_model_reports_local_instructions_and_never_uses_s3(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"US_VISA_MODEL_FILE": ""}), \
                patch("us_visa.pipeline.prediction_pipeline.PROJECT_ROOT", Path(tmp)), \
                patch("us_visa.pipeline.prediction_pipeline.USvisaEstimator") as registry:
            with self.assertRaisesRegex(ValueError, "python demo.py"):
                USvisaClassifier.from_environment()
            with self.assertRaisesRegex(USvisaException, "python demo.py"):
                USvisaClassifier().predict(pd.DataFrame([sample_case()]))
            registry.assert_not_called()

    def test_csv_predictions_use_local_model_without_aws(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.pkl"
            model.write_bytes(dill.dumps(SampleModel()))
            inputs = Path(tmp) / "cases.csv"
            cases = [sample_case(case_id="01"), sample_case(case_id="02", has_job_experience="N")]
            pd.DataFrame(cases).to_csv(inputs, index=False)
            output = io.StringIO()
            with (
                patch.dict(os.environ, {"US_VISA_MODEL_FILE": str(model)}),
                patch("predict_csv.load_dotenv"),
                patch("us_visa.pipeline.prediction_pipeline.USvisaEstimator") as s3,
                redirect_stdout(output),
            ):
                predict_csv.main(["--csv", str(inputs)])
            s3.assert_not_called()
            expected = ["case_id,predicted_case_status", "01,Certified", "02,Denied"]
            self.assertEqual(output.getvalue().splitlines(), expected)

    def test_invalid_local_model_fails_instead_of_using_s3(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "invalid.pkl"
            model.write_bytes(dill.dumps(None))
            with patch.dict(os.environ, {"US_VISA_MODEL_FILE": str(model)}):
                with self.assertRaisesRegex(ValueError, "US_VISA_MODEL_FILE"):
                    USvisaClassifier.from_environment()

    def test_pinned_release_uses_same_validation_and_labels_without_aws(self):
        classifier = USvisaClassifier(snapshot=SampleModel())
        with patch("us_visa.pipeline.prediction_pipeline.USvisaEstimator") as estimator:
            rows = pd.DataFrame([sample_case(), sample_case(has_job_experience="N")])
            self.assertEqual(classifier.predict(rows), ["Certified", "Denied"])
            with self.assertRaisesRegex(ValueError, "prevailing_wage"):
                classifier.predict(rows.assign(prevailing_wage=0))
            with self.assertRaisesRegex(ValueError, "pinned"):
                classifier.refresh_model()
            estimator.assert_not_called()

    def test_establishment_year_and_existing_age_inputs(self):
        case = USvisaData(**sample_case(no_of_employees="500", has_job_experience=" y ", unit_of_wage="year"))
        self.assertEqual(case.get_usvisa_input_data_frame().iloc[0].to_dict(), sample_case())
        self.assertEqual(case.get_usvisa_data_as_dict()["yr_of_estab"], [2005])

        legacy = sample_case()
        legacy.pop("yr_of_estab")
        age_case = USvisaData(**legacy, company_age=19)
        self.assertNotIn("yr_of_estab", age_case.get_usvisa_data_as_dict())
        self.assertEqual(age_case.get_usvisa_data_as_dict()["company_age"], [19])
        with self.assertRaisesRegex(ValueError, "company_age"):
            USvisaData(**legacy, company_age=-4)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            USvisaData(**sample_case(company_age=19))

    def test_bad_values_rejected_before_s3_even_in_later_rows(self):
        invalid = {
            "no_of_employees": [-12, 3.5, True, None],
            "prevailing_wage": [0, -1, float("nan"), float("inf"), "bad"],
            "yr_of_estab": [0, 2001.5, date.today().year + 1],
            "has_job_experience": ["", "unknown"],
            "full_time_position": [None, "YES"],
            "requires_job_training": ["   "],
            "continent": [" "],
            "education_of_employee": [None],
            "region_of_employment": [123],
            "unit_of_wage": ["day"],
        }
        classifier = USvisaClassifier()
        with patch("us_visa.pipeline.prediction_pipeline.USvisaEstimator") as estimator:
            for field, values in invalid.items():
                for value in values:
                    with self.subTest(field=field, value=value):
                        row = sample_case(**{field: value})
                        with self.assertRaisesRegex(ValueError, field):
                            USvisaData(**row)
                        batch = pd.DataFrame([sample_case(), row], dtype=object)
                        with self.assertRaisesRegex(ValueError, f"Row 2: {field}"):
                            classifier.predict(batch)
            estimator.assert_not_called()

    def test_bad_frames_and_conflicting_inputs_rejected_before_s3(self):
        case = pd.DataFrame([sample_case()])
        frames = [
            case.iloc[:0], case.drop(columns="continent"), case.drop(columns="yr_of_estab"),
            case.assign(company_age=5), case.assign(unexpected=5),
            pd.concat([case, case[["continent"]]], axis=1),
        ]
        with patch("us_visa.pipeline.prediction_pipeline.USvisaEstimator") as estimator:
            for frame in frames:
                with self.assertRaises(ValueError):
                    USvisaClassifier().predict(frame)
            estimator.assert_not_called()

    def test_independent_configurations(self):
        first, second = USvisaClassifier(), USvisaClassifier()
        self.assertIsNot(first.prediction_pipeline_config, second.prediction_pipeline_config)
        with self.assertRaises(ValueError):
            USvisaPredictorConfig(model_refresh_seconds=-1)


class PredictionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.config = USvisaPredictorConfig(model_bucket_name="offline-visa-models", model_refresh_seconds=60, use_s3=True)
        self.key = {"Bucket": self.config.model_bucket_name, "Key": "model-registry/model.pkl"}
        client = boto3.session.Session(
            aws_access_key_id="testing", aws_secret_access_key="testing", region_name="ap-south-1"
        ).client("s3")
        self.stub = Stubber(client)
        self.stub.activate()
        self.addCleanup(self.stub.deactivate)
        self.addCleanup(self.stub.assert_no_pending_responses)
        connection = SimpleNamespace(s3_client=client, s3_resource=None)
        self.connect = self.enterContext(patch("us_visa.cloud_storage.aws_storage.S3Client", return_value=connection))
        self.clock = self.enterContext(patch("us_visa.pipeline.prediction_pipeline.monotonic", return_value=100.0))
        self.classifier = USvisaClassifier(self.config)
        self.case = pd.DataFrame([sample_case()])

    def add_model(self, version='"v1"', invert=False):
        body = io.BytesIO(dill.dumps(SampleModel(invert)))
        self.stub.add_response("get_object", {"Body": body, "ETag": version}, self.key)

    def test_labels_codes_row_order_and_reuse(self):
        self.add_model()
        cases = pd.DataFrame([
            sample_case(has_job_experience="N"), sample_case()
        ], index=[7, 2]).assign(case_id=["a", "b"], case_status=["Certified", "Denied"])
        original = cases.copy()
        self.assertEqual(self.classifier.predict(self.case), "Certified")
        self.assertEqual(self.classifier.predict_batch(self.case), ["Certified"])
        self.assertEqual(self.classifier.predict(cases), ["Denied", "Certified"])
        np.testing.assert_array_equal(self.classifier.predict_codes(cases), [1, 0])
        self.connect.assert_called_once()
        pd.testing.assert_frame_equal(cases, original)

    def test_refresh_checks_etag_and_only_downloads_changed_models(self):
        self.add_model()
        self.assertEqual(self.classifier.predict(self.case), "Certified")
        self.clock.return_value = 159.0
        self.assertEqual(self.classifier.predict(self.case), "Certified")
        self.clock.return_value = 160.0
        self.stub.add_response("head_object", {"ETag": '"v1"'}, self.key)
        self.assertEqual(self.classifier.predict(self.case), "Certified")
        self.stub.add_response("head_object", {"ETag": '"v2"'}, self.key)
        self.add_model('"v2"', invert=True)
        self.classifier.refresh_model()
        self.assertEqual(self.classifier.predict(self.case), "Denied")
        self.connect.assert_called_once()

    def test_missing_and_denied_models_propagate_without_double_wrapping(self):
        for code, status, text in [("NoSuchKey", 404, "Model not found"), ("AccessDenied", 403, "AccessDenied")]:
            with self.subTest(code=code):
                self.stub.add_client_error("get_object", code, http_status_code=status, expected_params=self.key)
                with self.assertRaisesRegex(USvisaException, text) as caught:
                    self.classifier.predict(self.case)
                self.assertNotIsInstance(caught.exception.__cause__, USvisaException)

    def test_failed_refresh_is_visible_and_retried(self):
        self.add_model()
        self.classifier.predict(self.case)
        self.stub.add_client_error("head_object", "AccessDenied", http_status_code=403, expected_params=self.key)
        with self.assertRaisesRegex(USvisaException, "AccessDenied"):
            self.classifier.refresh_model()
        self.stub.add_response("head_object", {"ETag": '"v2"'}, self.key)
        self.add_model('"v2"', invert=True)
        self.assertEqual(self.classifier.predict(self.case), "Denied")

    def test_bad_model_outputs_are_rejected(self):
        with patch("us_visa.pipeline.prediction_pipeline.USvisaEstimator") as estimator:
            for output in ([99], [], [0, 1], [[0]]):
                with self.subTest(output=output), self.assertRaises(USvisaException):
                    estimator.return_value.predict.return_value = output
                    USvisaClassifier(self.config).predict(self.case)

    def test_entry_point_loads_adjacent_env_and_keeps_existing_values(self):
        self.add_model()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            (root / ".env").write_text("VISA_TEST_VAR=from-file\nVISA_TEST_EXISTING=new\n", encoding="utf-8")
            os.environ.pop("VISA_TEST_VAR", None)
            os.environ["VISA_TEST_EXISTING"] = "original"
            path = root / "inputs.csv"
            self.case.assign(case_id="0001").to_csv(path, index=False)
            stdout = io.StringIO()
            with (
                patch.object(predict_csv, "__file__", str(root / "predict_csv.py")),
                patch.object(USvisaClassifier, "from_environment", return_value=self.classifier),
                redirect_stdout(stdout),
            ):
                predict_csv.main(["--csv", str(path)])
            self.assertEqual(os.environ["VISA_TEST_VAR"], "from-file")
            self.assertEqual(os.environ["VISA_TEST_EXISTING"], "original")
            self.assertEqual(stdout.getvalue().splitlines(), ["case_id,predicted_case_status", "0001,Certified"])
