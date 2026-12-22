import sys

import pandas as pd
from pymongo.errors import ServerSelectionTimeoutError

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
        except ServerSelectionTimeoutError as e:
            if "TLSV1_ALERT_INTERNAL_ERROR" in str(e):
                raise USvisaException(
                    "MongoDB TLS handshake failed before authentication (TLSV1_ALERT_INTERNAL_ERROR). "
                    "Check the Atlas project's IP access list for your current public IP, cluster status, "
                    "and any VPN or firewall on the connection. "
                    "For a local run, use python demo.py --csv Notebooks/Visadataset.csv"
                ) from e
            raise USvisaException(e, sys) from e
        except Exception as e:
            raise USvisaException(e, sys) from e
