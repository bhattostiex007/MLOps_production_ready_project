import argparse
from pathlib import Path

from dotenv import load_dotenv

from us_visa.components.data_drift import DataDrift
from us_visa.pipeline.training_pipeline import TrainPipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ingest visa cases or compare local snapshots.")
    parser.add_argument("--reference", type=Path, help="Baseline CSV for feature drift")
    parser.add_argument("--current", type=Path, help="Use a local CSV instead of reading MongoDB")
    args = parser.parse_args(argv)
    if args.current and not args.reference:
        parser.error("--current requires --reference")
    for path in (args.reference, args.current):
        if path and not path.is_file():
            parser.error(f"CSV file not found: {path}")

    if args.current:
        drift = DataDrift().run(args.reference, args.current)
    else:
        load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
        pipeline = TrainPipeline()
        artifact = pipeline.run_pipeline(reference_path=args.reference)
        print("Data ingestion completed successfully!")
        print(artifact)
        drift = pipeline.data_drift_artifact

    if drift is not None:
        print(f"Dataset drift detected: {drift.drift_detected} ({drift.drift_share:.1%} of features)")
        print("Drifted features:", ", ".join(drift.drifted_columns) or "none")
        print("YAML summary:", drift.drift_report_file_path)
        print("HTML report:", drift.html_report_file_path)


if __name__ == "__main__":
    main()
