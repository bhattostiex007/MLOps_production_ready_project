import argparse
from pathlib import Path

from dotenv import load_dotenv

from us_visa.pipeline.training_pipeline import TrainPipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ingest visa cases from MongoDB.")
    parser.parse_args(argv)
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    artifact = TrainPipeline().run_pipeline()
    print("Data ingestion completed successfully!")
    print(artifact)


if __name__ == "__main__":
    main()
