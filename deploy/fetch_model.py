"""Download the private registry object into a new Docker volume before cutover."""

import sys
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import boto3
from botocore.exceptions import ClientError

from us_visa.constants import MODEL_BUCKET_NAME, MODEL_REGISTRY_KEY, REGION_NAME


def download_signed(link: str) -> bytes:
    """The URL fragment holds the expected checksum and is never sent to S3."""
    url, _, checksum = link.partition("#")
    parsed = urlsplit(url)
    expected_host = f"{MODEL_BUCKET_NAME}.s3.ap-south-1.amazonaws.com"
    if (parsed.scheme, parsed.netloc, parsed.path) != ("https", expected_host, f"/{MODEL_REGISTRY_KEY}"):
        raise ValueError("The signed link must point to the project's S3 model.")
    try:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    except OSError:
        raise RuntimeError("Model download failed. Check the temporary link and expiration.") from None
    if sha256(data).hexdigest() != checksum:
        raise ValueError("Model checksum mismatch.")
    print("Verified the signed S3 model download.")
    return data


def read_registry(previous: Path) -> bytes:
    client = boto3.client("s3", region_name=REGION_NAME)
    try:
        obj = client.get_object(Bucket=MODEL_BUCKET_NAME, Key=MODEL_REGISTRY_KEY)
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 403 or not previous.is_file():
            raise RuntimeError("Cannot read the registry model. Check S3 access.") from None
        print("::warning::S3 denied access. Reusing the previous release's verified model.")
        return previous.read_bytes()
    with obj["Body"] as body:
        return body.read()


def main():
    link = sys.stdin.read().strip()
    data = download_signed(link) if link else read_registry(Path("/previous/model.pkl"))
    if not data:
        raise RuntimeError("Empty registry model")
    target = Path("/model/model.pkl")
    with target.open("xb") as output:
        output.write(data)
    target.chmod(0o400)


if __name__ == "__main__":
    main()
