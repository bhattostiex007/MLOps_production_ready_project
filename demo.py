import os
import certifi
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

mongodb_url = os.getenv("MONGODB_URL")

if not mongodb_url:
    raise ValueError("MONGODB_URL is missing")

try:
    with MongoClient(
        mongodb_url,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=10000
    ) as client:

        client.admin.command("ping")

        print("Successfully connected to MongoDB Atlas!")

except Exception as e:
    print("Connection failed:", type(e).__name__)