import argparse
from pathlib import Path

from dotenv import load_dotenv

from us_visa.constants import DEFAULT_TRAIN_CSV
from us_visa.exception import USvisaException
from us_visa.pipeline.training_pipeline import TrainPipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and score a visa classifier on the bundled CSV by default.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path, metavar="CSV", default=Path(DEFAULT_TRAIN_CSV),
                        help="Use another local input CSV.")
    source.add_argument("--mongodb", action="store_true", help="Read from MongoDB instead of the local CSV.")
    parser.add_argument(
        "--publish", action=argparse.BooleanOptionalAction, default=False,
        help="Opt in to S3 comparison and publication. This can incur AWS charges.",
    )
    parser.add_argument(
        "--reference", type=Path, metavar="CSV",
        help="Compare a historical ingestion CSV with this run's cases. Defaults to train versus test.",
    )
    args = parser.parse_args(argv)
    if not args.mongodb and not args.csv.is_file():
        parser.error(f"Input CSV does not exist: {args.csv}")
    if args.reference is not None and not args.reference.is_file():
        parser.error(f"Reference CSV does not exist: {args.reference}")
    if args.mongodb or args.publish:
        load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    pipeline = TrainPipeline()
    try:
        validation = pipeline.run_pipeline(
            reference_file_path=str(args.reference) if args.reference else None,
            input_csv_path=None if args.mongodb else str(args.csv),
            publish=args.publish,
        )
    except USvisaException as exc:
        raise SystemExit(str(exc)) from exc
    print("Ingestion, validation, transformation and model training completed.")
    print(validation.message)
    print("Validated training data:", validation.valid_train_file_path)
    print("Validated test data:", validation.valid_test_file_path)
    print("Drift report:", validation.drift_report_file_path)

    transformation = pipeline.data_transformation_artifact
    if transformation is not None:
        print("Preprocessor:", transformation.transformed_object_file_path)
        print("Training array:", transformation.transformed_train_file_path)
        print("Test array:", transformation.transformed_test_file_path)

    trainer = pipeline.model_trainer_artifact
    if trainer is not None:
        metrics = trainer.metric_artifact
        print(f"Selected {trainer.model_name} with {trainer.cv_accuracy:.2%} cross-validation accuracy.")
        print(f"Test accuracy {metrics.accuracy_score:.2%} | Majority baseline {trainer.baseline_accuracy:.2%}")
        print(
            f"Denied precision {metrics.precision_score:.2%} | "
            f"Recall {metrics.recall_score:.2%} | F1 {metrics.f1_score:.2%}"
        )
        target = pipeline.model_trainer_config.expected_accuracy
        goal_status = "met" if trainer.meets_target else "missed"
        print(f"Accuracy goal of {target:.0%} {goal_status}.")
        if not trainer.beats_baseline:
            print("Saved for review only because the model did not beat the majority baseline.")
        print("Model:", trainer.trained_model_file_path)
        print("Training report:", trainer.report_file_path)

    evaluation = pipeline.model_evaluation_artifact
    if evaluation is not None:
        print(f"Candidate Denied F1: {evaluation.trained_model_f1_score:.4f}")
        if evaluation.best_model_f1_score is None:
            print("No previous model at the configured S3 key.")
        else:
            print(f"Production Denied F1: {evaluation.best_model_f1_score:.4f}")
            print(f"F1 change: {evaluation.f1_improvement:+.4f}")
        if not evaluation.is_model_accepted:
            print("Model rejected. The registry is unchanged.")
    published = pipeline.model_pusher_artifact
    if published is not None:
        print(f"Published model: s3://{published.bucket_name}/{published.s3_model_path}")


if __name__ == "__main__":
    main()
