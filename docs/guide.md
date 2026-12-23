# VisaLens training and deployment guide

[Project overview](../README.md) · [Evaluation](#evaluation) · [Local predictions](#local-predictions) · [Model registry](#model-registry) · [Deployment](#deployment)

## Training modes

Start in the repository root with the [Python 3.11 environment](../README.md#run-locally) active. **Running `python demo.py` without flags can update S3.** Choose the input and publishing mode explicitly for experiments.

| Command | Source | Last step |
| --- | --- | --- |
| `python demo.py --csv Notebooks/Visadataset.csv` | Local CSV | Training and test metrics |
| `python demo.py --no-publish` | MongoDB | Training and test metrics |
| `python demo.py --csv Notebooks/Visadataset.csv --publish` | Local CSV | S3 comparison and conditional upload |
| `python demo.py` | MongoDB | S3 comparison and conditional upload |

For MongoDB, set `MONGODB_URL` with read access to `US_VISA.visa_data`. For publishing, use an AWS profile or environment credentials with access to the configured registry. The entry points read a project-root `.env` when needed and preserve existing shell variables. Keep credentials, downloaded keys and trained models out of Git.

## Validation and drift

The [ingestion step](../us_visa/components/data_ingestion.py) sorts by `case_id` and makes a stratified 80/20 split with seed 42. [Validation](../us_visa/components/data_validation.py) checks column names, types, missing values, finite numbers, case outcomes and duplicate or overlapping IDs. A schema failure stops the run.

The source CSV stays intact. Validation sets aside rows with negative employee counts for review.

| Included dataset | Training | Test |
| --- | ---: | ---: |
| Before validation | 20,384 | 5,096 |
| Set aside | 27 | 6 |
| Used for modeling | 20,357 | 5,090 |

Evidently compares the distributions of ten input features, excluding `case_id` and `case_status`. The default comparison checks the training and test splits from one batch. To check for change over time, compare a new batch against an earlier snapshot with the same schema.

```sh
python demo.py --csv current.csv --reference previous.csv
```

If at least five features drift, validation saves the report and stops before training. The report includes the feature tests and a summary under `data_drift.data.metrics`.

## Evaluation

The [trainer](../us_visa/components/model_trainer.py) ranks [14 configurations](../config/model.yaml) by mean accuracy across five stratified folds of the validated training data. Each fold learns its own encodings, transformations and scaling. The CatBoost comparison includes a SMOTEENN option applied only to training rows. Validation and test rows keep their original class proportions.

| Best configuration per family | Mean fold accuracy |
| --- | ---: |
| Histogram gradient boosting | 75.23% |
| CatBoost | 75.19% |
| XGBoost | 75.06% |
| Random forest | 74.97% |
| K-nearest neighbors | 73.43% |

Histogram gradient boosting won without resampling. The trainer refitted it on all 20,357 validated training cases. The following counts come from scoring the saved model on the 5,090 validated test cases.

| Actual status | Predicted Certified | Predicted Denied |
| --- | ---: | ---: |
| Certified | 2,931 | 470 |
| Denied | 820 | 869 |

Predicting Certified for every case gets 3,401 right. The selected model identifies 869 denied cases but misclassifies 470 certified cases, a net gain of **399**. Accuracy rises from **66.82% to 74.66%**. With Denied as the positive class, precision is **64.90%**, recall **51.45%** and F1 **0.5740**.

The top two cross-validation scores differ by only 0.04 percentage points. Earlier experiments also used this test split. Use a new, independent batch for a performance estimate before considering any real-world use. The [training notebook](../Notebooks/2_Feature_Engineering_and_Model_Training.ipynb) is a separate three-fold experiment.

### Files to inspect

Each run creates a separate `artifact/<run>/` directory.

| Relative path | Contents |
| --- | --- |
| `data_ingestion/feature_store/usvisa.csv` | Input snapshot suitable for a later drift comparison |
| `data_validation/valid/` and `data_validation/invalid/` | Accepted cases and any rows set aside |
| `data_validation/drift_report/report.yaml` | Feature distributions and drift decision |
| `data_transformation/transformed/` | NumPy train and test arrays, with the target last |
| `model_trainer/metrics.yaml` | Search settings, fold scores, test metrics and baseline |
| `model_trainer/trained_model/model.pkl` | Fitted preprocessor and classifier together |

If the winner fails to beat the majority baseline, the trainer saves it under `model_trainer/candidate/` for review and skips publication. The separate accuracy goal is informational.

## Local predictions

After training, copy the model path printed by `demo.py`. Only load a pickle you trained or obtained from a trusted source. In Bash or Zsh on Linux or macOS, replace `<run>` with the actual run directory.

```sh
export US_VISA_MODEL_FILE="artifact/<run>/model_trainer/trained_model/model.pkl"
python predict_csv.py --csv examples/prediction_cases.csv
python app.py
```

[PowerShell instructions](../README.md#run-locally) use the same variable. Both commands load the configured file once per process. Restart the server after switching files. If the variable is unset, the classifier loads the S3 model on demand and periodically checks for a changed ETag.

Use the [example CSV](../examples/prediction_cases.csv) as a template. The saved model produced the following output.

```csv
case_id,predicted_case_status
sample-01,Certified
sample-02,Denied
```

- Supply either `yr_of_estab` or `company_age`. The model uses its saved reference year to convert the establishment year to age.
- Use non-negative whole numbers for employee count and company age, positive finite wages, and `Hour`, `Week`, `Month` or `Year` as the wage unit. Flags use `Y` or `N`.
- The batch preserves row order and optional case IDs. Neither IDs nor existing outcomes enter the model. A validation error stops prediction for the batch.

## Model registry

The [registry settings](../us_visa/constants/__init__.py) specify the bucket, region and key `model-registry/model.pkl`. Configure your own bucket before publishing from a fork.

1. The [evaluator](../us_visa/components/model_evaluation.py) scores the candidate and current model on identical validated cases. Each uses its own fitted preprocessor.
2. The first qualifying model can be published when S3 reports `NoSuchKey`. Otherwise the candidate must improve Denied F1 by at least 0.02. Permission errors stop evaluation.
3. The [pusher](../us_visa/components/model_pusher.py) verifies the decision and file checksum. A conditional write prevents overwriting a concurrent update.

Publishing a model and deploying the web application are separate operations. Run the deployment workflow to serve a new snapshot on EC2.

## Deployment

[GitHub Actions](../.github/workflows/aws.yaml) runs offline tests on pull requests to `main`. Pushes and manual runs on `main` also build and check the Docker image, push it to private ECR and deploy the exact image digest.

| Setting | Purpose |
| --- | --- |
| `AWS_DEFAULT_REGION`, `ECR_REPO` | Repository secrets for the AWS region and ECR repository name or untagged URI |
| `AWS_ROLE_ARN` | Optional repository variable for an OIDC role scoped to the main branch. Otherwise the workflow uses the `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` secrets. |
| `PUBLIC_HOST` | Repository variable for the HTTPS hostname without scheme or path |

The dedicated Linux x64 runner `visa-ec2` needs Docker, Bash and curl. The deployment identity needs ECR login, push and pull access, plus `s3:GetObject` on the registry model. The [download step](../deploy/fetch_model.py) can reuse the previous verified snapshot on an S3 403 and emits a warning. Other download failures stop the release. For a new model, confirm the download succeeded. An optional one-release secret `VISA_MODEL_DOWNLOAD_URL` accepts a short-lived signed GET URL for the configured object followed by `#` and its SHA-256 checksum. Remove that secret after use.

The web container mounts the private model volume read-only and runs without AWS credentials. [Caddy](../deploy/https/Caddyfile) serves HTTPS on port 443. Port 8080 stays on loopback. Preserve the `us-visa-tls` certificate volume. If the EC2 public IP changes, update the IP-based hostname in `PUBLIC_HOST` and the README links, then rerun the workflow.

[Rollout](../deploy/rollout.sh) checks the form, assets, prediction and HTTPS on the host. A failed cutover restores the previous app when available. A separate GitHub-hosted job submits a sample case over public HTTPS. The `/healthz` endpoint checks the web process alone.
