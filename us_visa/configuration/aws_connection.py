import boto3

from us_visa.constants import REGION_NAME


class S3Client:
    """Use one session for the configured region and Boto3's credential providers."""

    def __init__(self, region_name: str = REGION_NAME):
        session = boto3.Session(region_name=region_name)
        self.s3_resource = session.resource("s3")
        self.s3_client = self.s3_resource.meta.client
