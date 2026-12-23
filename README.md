# US visa case prediction

[Open the VisaLens demo](https://visalens.13-233-200-216.sslip.io/) and select **Fill example** to try a sample prediction.

The Python pipeline ingests visa cases from MongoDB or a CSV, validates them against `config/schema.yaml`, checks feature drift with Evidently 0.2.8, transforms the splits and trains a classifier. When publishing is enabled, it evaluates the selected classifier against the current S3 model and uploads the winner if it meets the criteria below.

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

The tests use temporary files, simulated MongoDB data and stubbed S3 responses. They cover training, validation failures, prediction inputs and labels, model refresh, the F1 threshold, registry errors, concurrent writes and rejected uploads. They require no live credentials.

## Predict a single case in the browser

Start the FastAPI app from the repository root.

```powershell
python app.py
```

Open [the prediction form](http://127.0.0.1:8080/). Enter a case or choose **Fill example**, then select **Predict outcome**. Enter company age in whole years and use the wage unit that matches the amount. The model returns **Certified** or **Denied**. These labels are educational estimates and have no effect on an application.

The page and its assets load locally. The first valid prediction needs read access to the published S3 model. Both entry points load the adjacent `.env` and preserve variables already set in the shell. Neither trains, publishes or contacts MongoDB.

## Deploy the prediction service

[GitHub Actions](.github/workflows/aws.yaml) runs offline tests for pull requests to `main`. On a push to `main` or a manual run from that branch, it also builds the Python 3.11 image, checks the form and publishes to private Amazon ECR. The tag contains the commit SHA, run ID and attempt. The deployment pulls the exact digest returned by ECR.

The dedicated Linux x64 runner named `visa-ec2` needs Docker access, Bash, curl and available ports 443 and 8080. Allow public TCP 443 in the EC2 security group. Docker binds port 8080 to loopback for local checks. Keep untrusted jobs off this runner. Configure `AWS_DEFAULT_REGION` and `ECR_REPO` as repository secrets. Use the ECR repository name or its private URI without a tag.

For [GitHub OIDC](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws), set the repository variable `AWS_ROLE_ARN` to an IAM role trusted for this repository's `main` branch. The role needs ECR login, push and pull access and permission to read the registered S3 object. When that variable is unset, the workflow uses the existing `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` secrets. Remove those keys after testing OIDC.

Each release prepares a private Docker volume. The web container mounts it read-only via `US_VISA_MODEL_FILE` and starts without AWS keys or a MongoDB URL. Local predictions without this setting continue to check S3 for updates.

The deployment downloads the registered S3 model. If S3 returns 403, a code update can reuse the previous release's verified model and reports a warning. Other download failures stop the rollout. For the first release or a model change, grant the deployment identity `s3:GetObject` for the model and rerun on `main`. Alternatively, set the temporary Actions secret `VISA_MODEL_DOWNLOAD_URL` to a short-lived signed GET URL for the regional S3 object followed by `#` and its SHA-256 checksum. This takes priority over the runner credentials. Remove the secret after the release.

The [rollout script](deploy/rollout.sh) checks the form, static files and a real sample prediction before verifying HTTPS. It restores the previous app on a host-side failure. A separate GitHub-hosted job verifies the public HTTPS address and submits a sample case from outside EC2.

[Caddy](deploy/https/Caddyfile) handles HTTPS and certificate renewal on TCP 443. Keep the `us-visa-tls` volume across releases. The default sslip.io hostname encodes the current public IPv4 address. If the address changes, update the hostname in the `PUBLIC_HOST` repository variable and rerun the workflow on `main`. To keep the same link across address changes, point a domain you own to the server and set `PUBLIC_HOST` to that hostname without a protocol or path.

## Predict from a CSV

After publishing a model, run a prediction on [two sample cases](examples/prediction_cases.csv).

```powershell
python predict_csv.py --csv examples/prediction_cases.csv
```

`predict_csv.py` prints a CSV with `predicted_case_status` and the original `case_id` when present.

Use the sample file's column names. Each batch needs either `yr_of_estab` or `company_age`. Prefer `yr_of_estab` so the model calculates company age using its saved reference year. The identifier and any existing `case_status` are excluded from the model inputs.

Employee counts and company ages must be non-negative whole numbers. Wages must be positive and finite, with units of `Hour`, `Week`, `Month` or `Year`. Use `Y` or `N` for experience, training and full-time status. A bad row stops the batch before prediction and identifies the row and field.

### Reuse the classifier in Python

Configure AWS credentials in the calling process. Keep one classifier instance for repeated predictions.

```python
import pandas as pd
from us_visa.pipeline.prediction_pipeline import USvisaClassifier

classifier = USvisaClassifier()
cases = pd.read_csv("examples/prediction_cases.csv")
label = classifier.predict(cases.iloc[:1])
labels = classifier.predict_batch(cases)
```

`predict()` returns a single string for one case and a list for multiple cases. `predict_batch()` always returns a list in input order. `predict_codes()` returns a NumPy array with 0 for Certified and 1 for Denied.

The first valid request loads the model. By default the next request after five minutes checks its S3 ETag and downloads a replacement only if the object changed. Set `USvisaPredictorConfig(model_refresh_seconds=...)` to adjust that interval or call `classifier.refresh_model()` to check immediately. A failed refresh raises an error and the next request retries.

## Run the pipeline locally

This command runs ingestion, validation, transformation and training on the included dataset. It skips MongoDB, S3 and `.env`.

```powershell
python demo.py --csv Notebooks/Visadataset.csv
```

## Run the pipeline with MongoDB

1. Give the client read access to the `visa_data` collection in the `US_VISA` database.
2. Set `MONGODB_URL` in your shell or add a file named `.env` beside `demo.py`. Replace the placeholder below with your MongoDB connection string. Keep the file out of version control.

   ```dotenv
   MONGODB_URL=<your MongoDB connection string>
   ```

3. Run the entry point from the repository root. **The default MongoDB run can update the S3 model.** Use `python demo.py --no-publish` to stop after training.

   ```powershell
   python demo.py
   ```

`demo.py` loads the local `.env` for MongoDB or S3 runs and preserves values already set in the shell. If you call `TrainPipeline` directly, configure the environment in the calling process.

If MongoDB reports `TLSV1_ALERT_INTERNAL_ERROR`, check the cluster status and verify that the network's current public IP is in the [Atlas project IP access list](https://www.mongodb.com/docs/atlas/security/ip-access-list/). A VPN or firewall may also affect this connection. Keep TLS certificate verification enabled. MongoDB errors stop the run without switching to a local CSV.

## Model evaluation and publishing

| Command | Input | S3 behavior |
|---|---|---|
| `python demo.py --csv Notebooks/Visadataset.csv` | Local CSV | Offline training |
| `python demo.py --csv Notebooks/Visadataset.csv --publish` | Local CSV | Evaluate and publish if accepted |
| `python demo.py --no-publish` | MongoDB | Stop after training |
| `python demo.py` | MongoDB | Evaluate and publish if accepted |

Configure Boto3 credentials in your environment or through an AWS profile. The project `.env` can hold `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and, for temporary credentials, `AWS_SESSION_TOKEN`. Keep credentials and downloaded key files out of Git.

The registry uses the bucket and region in [the project constants](us_visa/constants/__init__.py) and the exact key `model-registry/model.pkl`. A root-level `model.pkl` or a similarly named backup is outside this registry. Only use a trusted bucket because loading the serialized model executes Python deserialization.

The AWS identity needs permission to read and write the registry object. For a first upload, S3 may return access denied for a missing object when the identity lacks `s3:ListBucket`. See [S3 GetObject permissions](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html). Only `NoSuchKey` counts as an empty registry. Permission failures, missing buckets and unreadable models stop the run.

1. A candidate must beat the majority-class accuracy baseline before comparison.
2. The evaluator loads the saved candidate and scores it on the validated test CSV. When a registry model exists, it scores that model on the same raw rows. Each model applies its own fitted preprocessor.
3. The first qualifying candidate can be published. Replacing an existing model requires a positive increase of at least `0.02` in F1 for `Denied`. A tie keeps the existing model.
4. The pusher checks the decision, destination and local model checksum. It uses a [conditional S3 write](https://docs.aws.amazon.com/AmazonS3/latest/API/API_PutObject.html) so a conflicting registry update stops publication. The local file stays available.

For Python callers, `pipeline.run_pipeline(publish=False)` skips S3, and `publish=True` enables it for either input. Check `pipeline.model_evaluation_artifact` for both F1 scores and the decision. The first publication has no prior F1 or improvement value. `pipeline.model_pusher_artifact` contains the bucket and key only after a successful upload.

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

The configured training accuracy goal is informational. A winner that beats the majority baseline is saved in `trained_model/model.pkl`. Otherwise the pipeline saves `candidate/model.pkl` for review and stops before any later stages. Both files bundle preprocessing and classification for prediction from the original input columns.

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
