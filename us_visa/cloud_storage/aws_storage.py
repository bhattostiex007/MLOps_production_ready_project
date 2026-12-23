import sys
from contextlib import closing
from io import StringIO
from pathlib import Path

import dill
import pandas as pd
from botocore.exceptions import ClientError

from us_visa.configuration.aws_connection import S3Client
from us_visa.exception import USvisaException


class SimpleStorageService:
    """S3 operations for individual objects and the model registry."""

    def __init__(self):
        connection = S3Client()
        self.s3_resource = connection.s3_resource
        self.s3_client = connection.s3_client

    def _get_object_if_present(self, bucket_name: str, s3_key: str):
        """Only a missing key means that the registry has no model."""
        try:
            return self.s3_client.get_object(Bucket=bucket_name, Key=s3_key)
        except ClientError as error:
            if error.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise USvisaException(error, sys) from error
        except Exception as error:
            raise USvisaException(error, sys) from error

    def s3_key_path_available(self, bucket_name: str, s3_key: str) -> bool:
        response = self._get_object_if_present(bucket_name, s3_key)
        if response is None:
            return False
        response["Body"].close()
        return True

    def get_model_etag(self, bucket_name: str, model_name: str) -> str:
        """Check the current registry version without downloading model bytes."""
        try:
            metadata = self.s3_client.head_object(Bucket=bucket_name, Key=model_name)
            return metadata["ETag"]
        except Exception as error:
            raise USvisaException(error, sys) from error

    def load_model_if_present(self, model_name: str, bucket_name: str):
        """Read the model and its ETag from the same response in the trusted registry."""
        response = self._get_object_if_present(bucket_name, model_name)
        if response is None:
            return None
        try:
            with closing(response["Body"]) as body:
                model = dill.loads(body.read())
            if not callable(getattr(model, "predict", None)) or not response.get("ETag"):
                raise ValueError("The registry object is missing a model or its ETag.")
            return model, response["ETag"]
        except Exception as error:
            raise USvisaException(error, sys) from error

    def load_model(self, model_name: str, bucket_name: str, model_dir: str | None = None):
        key = f"{model_dir.rstrip('/')}/{model_name}" if model_dir else model_name
        result = self.load_model_if_present(key, bucket_name)
        if result is None:
            raise USvisaException(f"Model not found at s3://{bucket_name}/{key}")
        return result[0]

    def upload_model(self, content: bytes, bucket_name: str, key: str, expected_etag: str | None):
        """Publish only if the registry still matches the state we evaluated."""
        condition = {"IfNoneMatch": "*"} if expected_etag is None else {"IfMatch": expected_etag}
        try:
            self.s3_client.put_object(Bucket=bucket_name, Key=key, Body=content, **condition)
        except ClientError as error:
            if error.response["Error"]["Code"] in {"PreconditionFailed", "ConditionalRequestConflict"}:
                raise USvisaException("The registry changed during evaluation. Re-evaluate before publishing.") from error
            raise USvisaException(error, sys) from error
        except Exception as error:
            raise USvisaException(error, sys) from error

    def get_bucket(self, bucket_name: str):
        return self.s3_resource.Bucket(bucket_name)

    def get_file_object(self, filename: str, bucket_name: str):
        return self.s3_resource.Object(bucket_name, filename)

    @staticmethod
    def read_object(object_name, decode: bool = True, make_readable: bool = False):
        try:
            with closing(object_name.get()["Body"]) as body:
                content = body.read()
            if not decode:
                return content
            text = content.decode("utf-8")
            return StringIO(text) if make_readable else text
        except Exception as error:
            raise USvisaException(error, sys) from error

    def create_folder(self, folder_name: str, bucket_name: str) -> None:
        key = folder_name.rstrip("/") + "/"
        if not self.s3_key_path_available(bucket_name, key):
            self.s3_client.put_object(Bucket=bucket_name, Key=key, Body=b"")

    def upload_file(self, from_filename: str, to_filename: str, bucket_name: str, remove: bool = True):
        try:
            self.s3_client.upload_file(from_filename, bucket_name, to_filename)
            if remove:
                Path(from_filename).unlink()
        except Exception as error:
            raise USvisaException(error, sys) from error

    def upload_df_as_csv(
        self, data_frame: pd.DataFrame, local_filename: str, bucket_filename: str, bucket_name: str
    ) -> None:
        data_frame.to_csv(local_filename, index=False)
        self.upload_file(local_filename, bucket_filename, bucket_name)

    def get_df_from_object(self, object_) -> pd.DataFrame:
        content = self.read_object(object_, make_readable=True)
        return pd.read_csv(content, na_values="na")

    def read_csv(self, filename: str, bucket_name: str) -> pd.DataFrame:
        return self.get_df_from_object(self.get_file_object(filename, bucket_name))
