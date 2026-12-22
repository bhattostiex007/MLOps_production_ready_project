# US visa case prediction

The Python pipeline ingests visa cases from MongoDB or a CSV, validates them against `config/schema.yaml`, checks feature drift with Evidently 0.2.8, transforms the splits and trains a classifier. Each run records the candidate scores and the selected model's performance on the reserved cases. Model comparison against a deployed version and publishing are future stages.

## Set up the project

Use Python 3.11. Run these commands from the repository root in a Conda-enabled terminal. If you already have a `visa_env` environment, skip the first command.

```powershell
conda create --name visa_env python=3.11 pip
conda activate visa_env
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file includes the editable installation of `us_visa`. Import the training pipeline from `us_visa.pipeline.training_pipeline`. Restart any open notebook kernels after changing these dependencies.

## Test offline

```powershell
python -m unittest discover -s test -v
```

The tests use temporary files and a simulated MongoDB source. They cover ingestion, validation failures, Evidently comparisons, preprocessing and resampling within training folds, preservation of test rows, scoring and predictions from saved models. They require no credentials.

## Run the pipeline locally

This command runs ingestion, validation, transformation and training on the included dataset. It skips MongoDB and `.env`.

```powershell
python demo.py --csv Notebooks/Visadataset.csv
```

## Run the pipeline with MongoDB

1. Give the client read access to the `visa_data` collection in the `US_VISA` database.
2. Set `MONGODB_URL` in your shell or add a file named `.env` beside `demo.py`. Replace the placeholder below with your MongoDB connection string. Keep the file out of version control.

   ```dotenv
   MONGODB_URL=<your MongoDB connection string>
   ```

3. Run the entry point from the repository root.

   ```powershell
   python demo.py
   ```

`demo.py` loads the local `.env` and preserves any value already set in the shell. If you call `TrainPipeline` directly, set the environment variable before starting the pipeline.

If MongoDB reports `TLSV1_ALERT_INTERNAL_ERROR`, check the cluster status and verify that the network's current public IP is in the [Atlas project IP access list](https://www.mongodb.com/docs/atlas/security/ip-access-list/). A VPN or firewall may also affect this connection. Keep TLS certificate verification enabled. MongoDB errors stop the run without switching to a local CSV.

## Output files

Every run creates its own directory under `artifact/` with a timestamp and a unique suffix.

```text
artifact/<run>/
├── data_ingestion/
│   ├── feature_store/usvisa.csv
│   └── ingested/
│       ├── train.csv
│       └── test.csv
├── data_validation/
│   ├── valid/
│   │   ├── train.csv
│   │   └── test.csv
│   ├── invalid/
│   │   ├── train.csv
│   │   └── test.csv
│   └── drift_report/report.yaml
├── data_transformation/
│   ├── transformed/
│   │   ├── train.npy
│   │   └── test.npy
│   └── transformed_object/preprocessing.pkl
└── model_trainer/
    ├── metrics.yaml
    └── trained_model/model.pkl
```

The export removes MongoDB's `_id` and treats the string `na` as missing. An empty collection stops ingestion. A missing or duplicate `case_id` or a missing `case_status` stops the split so the two sets cannot share a case. The pipeline warns about negative employee counts and retains those rows for review.

The split sorts by case ID, uses seed 42 and stratifies by outcome. The included dataset has 25,480 rows, yielding 20,384 training cases and 5,096 test cases.

## Validation and drift

Validation checks both CSVs for empty input, missing or unexpected columns, incorrect types, blank or missing values, non-finite numbers and duplicate or overlapping case IDs. Outcomes must be `Certified` or `Denied`. A schema failure stops the run before drift detection.

Validation moves rows with negative employee counts into separate review files under `invalid/` while preserving every ingestion CSV. Each review file exists only when its split has rejected rows. With the included data, 27 training rows and 6 test rows are set aside. This leaves 20,357 training rows and 5,090 test rows. Each split must retain usable rows and the training split must retain both outcomes.

By default, Evidently compares the training and test distributions. This checks the split. To measure change over time, pass an earlier ingestion snapshot with the same 12-column schema and run against a newer MongoDB batch.

```powershell
python demo.py --reference "artifact/<previous-run>/data_ingestion/feature_store/usvisa.csv"
```

Replace `<previous-run>` with the directory name for the reference run. This mode compares the historical data with the combined current splits. Both sides exclude rows with negative employee counts. Choose separate time periods so the comparison reflects new cases.

Both modes use ten input features, excluding `case_id` and `case_status`. The YAML file records the comparison, row counts, per-feature tests and the summary under `data_drift.data.metrics`. If at least half the features drift, the pipeline keeps the report, stops with a nonzero exit code and skips the `valid/` files.

`TrainPipeline.run_pipeline()` returns a `DataValidationArtifact` on success and raises `USvisaException` on failure. For validation failures, inspect `pipeline.data_validation_artifact` on the pipeline instance. Its drift status and report path are `None` when validation skips drift detection. Use `pipeline.start_data_ingestion()` to run ingestion alone.

## Data transformation

After validation passes, the pipeline fits preprocessing on the validated training CSV. It calculates `company_age` from `yr_of_estab` and saves the reference year in the preprocessor so prediction uses the same calculation. It excludes `case_id` and `case_status` from the features.

The schema defines the order of the education levels and binary flags. Unseen ordinal categories map to `-1`. Unseen one-hot categories produce zeros for that field. A Yeo-Johnson transformation standardizes employee counts and company age. A separate scaler standardizes wages.

For imbalanced training data, SMOTEENN uses seed 42 to oversample the minority class and remove ambiguous examples. The test array keeps every validated test row in its original order. Both arrays store the target in the last column, with `Certified` encoded as 0 and `Denied` as 1.

Use the pipeline instance to find the files for a run.

```python
from us_visa.pipeline.training_pipeline import TrainPipeline

pipeline = TrainPipeline()
validation = pipeline.run_pipeline(input_csv_path="Notebooks/Visadataset.csv")
transformation = pipeline.data_transformation_artifact
print(transformation.transformed_train_file_path)
print(transformation.transformed_test_file_path)
print(transformation.transformed_object_file_path)
trainer = pipeline.model_trainer_artifact
print(trainer.trained_model_file_path)
print(trainer.report_file_path)
```

## Model training

[The model configuration](config/model.yaml) defines a five-fold stratified search across KNN, Random Forest, histogram gradient boosting, CatBoost and XGBoost. The search uses seed 42 and ranks the candidates by mean validation accuracy.

The trainer starts from the validated training CSV. Each fold fits a fresh copy of the preprocessing steps on its own training rows. The CatBoost comparison also tests SMOTEENN inside each training fold. Validation folds keep their original rows. The trainer uses the resampled `train.npy` only for a final fit if the winning configuration uses SMOTEENN. Otherwise it transforms all validated training rows with the saved preprocessor.

After selection, the trainer scores one model on `test.npy`. The report includes the candidate settings, cross-validation scores, accuracy, precision, recall and F1. The positive class is `Denied`. The baseline always predicts the most frequent label in the validated training CSV.

The 80% accuracy goal is informational. A winner that beats the majority baseline is saved in `trained_model/model.pkl`. Otherwise the pipeline saves `candidate/model.pkl` for review and stops before any later stages. Both files bundle preprocessing and classification for prediction from the original input columns.

### Results on the included CSV

Histogram gradient boosting without resampling ranked first across 14 configurations. It averaged 75.23% accuracy across training folds and classified 3,800 of the 5,090 validated test cases correctly. The majority baseline scored 66.82%.

| Model | Test accuracy | Denied precision | Denied recall | Denied F1 |
|---|---:|---:|---:|---:|
| Earlier KNN | 66.95% | 50.15% | 71.11% | 58.81% |
| Histogram gradient boosting | 74.66% | 64.90% | 51.45% | 57.40% |

The selected model improved overall accuracy and precision while catching fewer denied cases. Earlier experiments used this same test split. Use a fresh independent batch to measure performance before deployment.

## Run the notebooks

Select the Python 3.11 environment as the kernel and use `Notebooks/` as the working directory. The EDA and training notebooks read the local `Visadataset.csv`. The MongoDB demo requires the connection string and limits previews to five documents.

- [Exploratory analysis](Notebooks/1_EDA_US_visa%20%281%29.ipynb) examines the columns, distributions and case outcomes.
- [Feature engineering and model training](Notebooks/2_Feature_Engineering_and_Model_Training.ipynb) uses the same split as ingestion. Preprocessing and SMOTEENN are fitted inside each training fold. Three-fold cross-validation selects the model by mean accuracy. The final evaluation uses the reserved cases at their original class proportions. The notebook treats `Denied` as the positive class.

## Next stage

The next stage is comparing the trained model with a previous version. The model evaluation and model pusher calls remain commented out in the training pipeline.
