import argparse
from pathlib import Path

from dotenv import load_dotenv

from us_visa.exception import USvisaException
from us_visa.pipeline.training_pipeline import TrainPipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ingest, validate and transform visa cases from MongoDB or a local CSV.")
    parser.add_argument(
        "--csv", type=Path, metavar="CSV", help="Use a local input CSV and skip MongoDB entirely."
    )
    parser.add_argument(
        "--reference", type=Path, metavar="CSV",
        help="Compare a historical ingestion CSV with this run's cases. Defaults to train versus test.",
    )
    args = parser.parse_args(argv)
    if args.csv is not None and not args.csv.is_file():
        parser.error(f"Input CSV does not exist: {args.csv}")
    if args.reference is not None and not args.reference.is_file():
        parser.error(f"Reference CSV does not exist: {args.reference}")
    if args.csv is None:
        load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    pipeline = TrainPipeline()
    try:
        validation = pipeline.run_pipeline(
            reference_file_path=str(args.reference) if args.reference else None,
            input_csv_path=str(args.csv) if args.csv else None,
        )
    except USvisaException as exc:
        raise SystemExit(str(exc)) from exc
    print("Ingestion, validation and transformation completed successfully.")
    print(validation.message)
    print("Validated training data:", validation.valid_train_file_path)
    print("Validated test data:", validation.valid_test_file_path)
    print("Drift report:", validation.drift_report_file_path)

    transformation = pipeline.data_transformation_artifact
    if transformation is not None:
        print("Preprocessor:", transformation.transformed_object_file_path)
        print("Training array:", transformation.transformed_train_file_path)
        print("Test array:", transformation.transformed_test_file_path)


if __name__ == "__main__":
    main()
