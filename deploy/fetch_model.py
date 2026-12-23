"""Download the private registry object into a new Docker volume before cutover."""

from pathlib import Path

import boto3

from us_visa.constants import MODEL_BUCKET_NAME, MODEL_REGISTRY_KEY, REGION_NAME


def main():
    client = boto3.client("s3", region_name=REGION_NAME)
    target = Path("/model/model.pkl")
    with target.open("xb") as output:
        client.download_fileobj(MODEL_BUCKET_NAME, MODEL_REGISTRY_KEY, output)
    if not target.stat().st_size:
        raise RuntimeError("Empty registry model")
    target.chmod(0o400)


if __name__ == "__main__":
    main()
