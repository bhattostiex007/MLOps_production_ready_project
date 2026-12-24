"""Predict visa cases from a CSV and write the results to standard output."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from us_visa.exception import USvisaException
from us_visa.pipeline.prediction_pipeline import USvisaClassifier


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict visa case outcomes with US_VISA_MODEL_FILE or the latest local trained model."
    )
    parser.add_argument("--csv", type=Path, required=True, help="CSV containing one or more cases.")
    args = parser.parse_args(argv)

    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    try:
        cases = pd.read_csv(args.csv, dtype={"case_id": "string"}, skip_blank_lines=False)
        labels = USvisaClassifier.from_environment().predict_batch(cases)
    except (OSError, ValueError, USvisaException) as error:
        raise SystemExit(f"Prediction failed. {error}") from error

    output = pd.DataFrame({"predicted_case_status": labels})
    if "case_id" in cases:
        output.insert(0, "case_id", cases["case_id"])
    output.to_csv(sys.stdout, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
