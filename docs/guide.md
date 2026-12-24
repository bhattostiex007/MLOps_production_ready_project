# VisaLens training and prediction guide

[Project overview](../README.md) · [Evaluation](#evaluation) · [Local predictions](#local-predictions) · [Model registry](#model-registry) · [Deployment](#deployment)

## Training modes

From the [project root](../README.md#run-locally), run `python demo.py` to train on `Notebooks/Visadataset.csv`. Validation, model selection, evaluation and model storage all run on your computer. The default command does not need a .env file.

| Command | Source | Last step |
| --- | --- | --- |
| `python demo.py` | Bundled CSV | Local model and metrics |
| `python demo.py --csv cases.csv` | Your CSV | Local model and metrics |
| `python demo.py --mongodb` | MongoDB | Local model and metrics |
| `python demo.py --publish` | Bundled CSV | S3 comparison and conditional upload |

**Optional cloud integrations can cost money.** MongoDB requires `--mongodb` and a `MONGODB_URL` with read access to `US_VISA.visa_data`. Only `--publish` enables S3 evaluation and publication, independently of the data source. Keep credentials and model files out of Git. Existing credentials alone do not enable either service. Run only the local commands above to avoid cloud usage. The MongoDB demonstration notebook is a separate, connected example.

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

Run from the project root. Both commands load the most recently modified `artifact/<run>/model_trainer/trained_model/model.pkl` once per process. They ignore candidate models and stop with an error if a model is unavailable. Keep only trusted pickles in this directory.

```sh
python predict_csv.py --csv examples/prediction_cases.csv
python app.py
```

To pin a particular file, set `US_VISA_MODEL_FILE` in your shell or in the project-root `.env`. For example, replace `<run>` with the folder printed by the trainer.

```powershell
$env:US_VISA_MODEL_FILE = "artifact/<run>/model_trainer/trained_model/model.pkl"
```

In Bash or Zsh use `export US_VISA_MODEL_FILE="artifact/<run>/model_trainer/trained_model/model.pkl"`. Restart the app after changing models. To return to automatic selection, unset the variable and remove any matching entry in `.env`.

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

The programmatic S3 reader requires `USvisaPredictorConfig(use_s3=True)`. The web and CSV commands only read local models.

## Deployment

[GitHub Actions](../.github/workflows/ci.yaml) checks pushes and pull requests to `main` and supports manual test runs. It uses a standard GitHub-hosted Linux runner with read-only repository access. It has no deployment jobs, AWS credentials or dependency on an EC2 runner.

The [archived workflow](../deploy/aws.yaml.example) documents the former Docker, ECR and EC2 setup. It sits outside the workflows directory. The [rollout script](../deploy/rollout.sh) and [HTTPS configuration](../deploy/https/Caddyfile) are available for reference. Running those cloud deployment steps requires separate infrastructure and can incur charges.

Changing the code leaves any existing cloud resources in place. If retiring an old deployment, first confirm that a local prediction works and save anything you need from the server. Then review EC2, its volumes and snapshots, public IPs, ECR images, S3 object versions, and any external database plan. Verify current usage in the provider's billing dashboard.
