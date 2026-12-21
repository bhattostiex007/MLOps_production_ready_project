import os
import sys

import certifi
import pymongo

from us_visa.constants import DATABASE_NAME, MONGODB_URL_KEY
from us_visa.exception import USvisaException


class MongoDBClient:
    """Share a PyMongo client and select the requested database."""

    client = None

    def __init__(self, database_name: str = DATABASE_NAME) -> None:
        try:
            if MongoDBClient.client is None:
                mongo_db_url = os.getenv(MONGODB_URL_KEY, "").strip()
                if not mongo_db_url:
                    raise ValueError(f"Environment key {MONGODB_URL_KEY} is not set.")
                MongoDBClient.client = pymongo.MongoClient(
                    mongo_db_url, tlsCAFile=certifi.where()
                )
            self.client = MongoDBClient.client
            self.database = self.client[database_name]
            self.database_name = database_name
        except Exception as e:
            raise USvisaException(e, sys) from e
