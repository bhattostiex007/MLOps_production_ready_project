import io
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError

from deploy.fetch_model import download_signed, read_registry
from us_visa.constants import MODEL_BUCKET_NAME, MODEL_REGISTRY_KEY


class DeploymentModelTests(unittest.TestCase):
    @patch("deploy.fetch_model.urlopen")
    def test_signed_model_is_restricted_to_the_registry_and_checksum(self, urlopen):
        url = f"https://{MODEL_BUCKET_NAME}.s3.ap-south-1.amazonaws.com/{MODEL_REGISTRY_KEY}?signature=sample"
        data = b"test model"
        checksum = sha256(data).hexdigest()
        urlopen.side_effect = [io.BytesIO(data), io.BytesIO(b"other")]
        self.assertEqual(download_signed(f"{url}#{checksum}"), data)
        urlopen.assert_called_once_with(url, timeout=30)
        with self.assertRaisesRegex(ValueError, "checksum"):
            download_signed(f"{url}#{checksum}")
        with self.assertRaisesRegex(ValueError, "project"):
            download_signed(f"https://example.org/model.pkl#{checksum}")
        self.assertEqual(urlopen.call_count, 2)

    @patch("deploy.fetch_model.boto3.client")
    def test_only_denied_access_can_reuse_a_previous_release(self, client):
        request = client.return_value.get_object
        with tempfile.TemporaryDirectory() as tmp:
            previous = Path(tmp) / "model.pkl"
            request.side_effect = ClientError({"ResponseMetadata": {"HTTPStatusCode": 403}}, "GetObject")
            with self.assertRaises(RuntimeError):
                read_registry(previous)
            previous.write_bytes(b"prior")
            with patch("builtins.print") as warning:
                self.assertEqual(read_registry(previous), b"prior")
            self.assertIn("::warning::", warning.call_args.args[0])
            request.side_effect = ClientError({"ResponseMetadata": {"HTTPStatusCode": 404}}, "GetObject")
            with self.assertRaises(RuntimeError):
                read_registry(previous)
            request.side_effect = None
            request.return_value = {"Body": io.BytesIO(b"updated")}
            self.assertEqual(read_registry(previous), b"updated")
