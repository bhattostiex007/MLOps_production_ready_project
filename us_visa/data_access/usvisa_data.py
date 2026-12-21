import sys

import pandas as pd

from us_visa.configuration.mongo_db_connection import MongoDBClient
from us_visa.exception import USvisaException
from us_visa.logger import logging


class USvisaData:
    """Read case records from the configured MongoDB database."""

    def __init__(self):
        self.mongo_client = MongoDBClient()

    def export_collection_as_dataframe(
        self, collection_name: str, database_name: str | None = None
    ) -> pd.DataFrame:
        """Return all documents without the MongoDB identifier."""
        try:
            database = self.mongo_client.database
            if database_name is not None:
                database = self.mongo_client.client[database_name]
            df = pd.DataFrame(list(database[collection_name].find()))
            logging.info("Read %d documents from MongoDB collection %s", len(df), collection_name)
            df = df.drop(columns=["_id"], errors="ignore")
            return df.mask(df.eq("na")).infer_objects(copy=False)
        except Exception as e:
            raise USvisaException(e, sys) from e
