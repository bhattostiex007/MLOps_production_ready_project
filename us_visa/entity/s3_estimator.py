from hashlib import sha256
from pathlib import Path

from pandas import DataFrame

from us_visa.cloud_storage.aws_storage import SimpleStorageService
from us_visa.entity.estimator import USvisaModel
from us_visa.exception import USvisaException


class USvisaEstimator:
    """Load and publish one model at an exact S3 key."""

    def __init__(self, bucket_name: str, model_path: str):
        self.bucket_name = bucket_name
        self.model_path = model_path
        self.s3 = SimpleStorageService()
        self.loaded_model: USvisaModel | None = None
        self.etag: str | None = None

    def is_model_present(self, model_path: str) -> bool:
        return self.s3.s3_key_path_available(self.bucket_name, model_path)

    def load_if_present(self) -> bool:
        result = self.s3.load_model_if_present(self.model_path, self.bucket_name)
        if result is None:
            self.loaded_model = None
            self.etag = None
            return False
        self.loaded_model, self.etag = result
        return True

    def load_model(self) -> USvisaModel:
        if not self.load_if_present():
            raise USvisaException(f"Model not found at s3://{self.bucket_name}/{self.model_path}")
        return self.loaded_model

    def refresh_model(self) -> None:
        """Load on first use, then download only when the S3 object has changed."""
        if self.loaded_model is None or self.s3.get_model_etag(self.bucket_name, self.model_path) != self.etag:
            self.load_model()

    def save_model(self, from_file: str, *, expected_sha256: str, expected_etag: str | None) -> None:
        content = Path(from_file).read_bytes()
        if sha256(content).hexdigest() != expected_sha256:
            raise USvisaException("The trained model changed after evaluation. Re-evaluate before publishing.")
        self.s3.upload_model(content, self.bucket_name, self.model_path, expected_etag)
        self.loaded_model = None
        self.etag = None

    def predict(self, dataframe: DataFrame):
        if self.loaded_model is None:
            self.load_model()
        return self.loaded_model.predict(dataframe)
