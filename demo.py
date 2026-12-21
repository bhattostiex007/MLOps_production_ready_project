# import os
# import certifi
# from dotenv import load_dotenv
# from pymongo import MongoClient

# load_dotenv()

# mongodb_url = os.getenv("MONGODB_URL")

# if not mongodb_url:
#     raise ValueError("MONGODB_URL is missing")

# try:
#     with MongoClient(
#         mongodb_url,
#         tlsCAFile=certifi.where(),
#         serverSelectionTimeoutMS=10000
#     ) as client:

#         client.admin.command("ping")

#         print("Successfully connected to MongoDB Atlas!")

# except Exception as e:
#     print("Connection failed:", type(e).__name__)

# from us_visa.logger import logging

# logging.info("Logging system started successfully")
# logging.warning("This is a warning message")
# logging.error("This is an error message")

# from us_visa.exception import USvisaException
# from us_visa.logger import logging


# def test_exception():
#     try:
#         return 10 / 0
#     except ZeroDivisionError as e:
#         raise USvisaException(e) from e


# if __name__ == "__main__":
#     try:
#         test_exception()
#     except USvisaException as e:
#         logging.error("%s", e)


# from us_visa.utils.main_utils import (
#     read_yaml_file,
#     write_yaml_file,
#     save_object,
#     load_object
# )

# data = {
#     "project": "US Visa Prediction",
#     "database": "US_VISA",
#     "collection": "visa_data"
# }

# # Test YAML operations
# write_yaml_file("test/config.yaml", data, replace=True)

# print(read_yaml_file("test/config.yaml"))

# # Test object serialization
# save_object("test/data.pkl", data)

# print(load_object("test/data.pkl"))

# import os
# mongo_db_url = os.getenv('MONGODB_URL')
# print(mongo_db_url)

from us_visa.pipline.training_pipeline import TrainPipeline


if __name__ == "__main__":

    pipeline = TrainPipeline()

    artifact = pipeline.run_pipeline()

    print("Data ingestion completed successfully!")

    print(artifact)
