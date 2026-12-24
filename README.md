# VisaLens

[**Run locally**](#run-locally) · [Training and prediction guide](docs/guide.md) · [Test runs](https://github.com/bhattostiex007/MLOps_production_ready_project/actions/workflows/ci.yaml)

VisaLens uses 10 details about an applicant, employer and job to predict **Certified** or **Denied**. The project takes 25,480 historical U.S. visa cases from data validation through model evaluation to a local FastAPI app. The default workflow needs no cloud account.

Select **Fill example**, then **Predict outcome** to try a fictional case. This educational demo cannot determine visa eligibility or check an application.

<img src="docs/visalens.png" width="680" alt="VisaLens form showing a Certified prediction for the example case">

## Model results

The selected model classified **399 more cases correctly** than a baseline that always predicts Certified.

| Approach | Correct out of 5,090 | Accuracy |
| --- | ---: | ---: |
| Majority baseline | 3,401 | 66.82% |
| Histogram gradient boosting | 3,800 | **74.66%** |

The model caught 869 of 1,689 denied cases (**51.45% recall**, **64.90% precision**). It missed the other 820. Earlier experiments used this split, so these figures are an internal benchmark. [See the confusion matrix and training procedure](docs/guide.md#evaluation).

## How it works

1. **Ingest and validate.** The [pipeline](us_visa/pipeline/training_pipeline.py) reads MongoDB or a CSV, checks the [schema](config/schema.yaml) and uses Evidently to detect drift. It set aside 33 rows with negative employee counts in the included dataset.
2. **Train and compare.** The trainer compares [14 configurations across five model families](config/model.yaml) using stratified five-fold cross-validation. Each fold fits preprocessing on its training rows.
3. **Save and serve.** The trainer saves a model locally when it beats the majority baseline. [FastAPI](app.py) and the [CSV command](predict_csv.py) both use the newest successful local model.
4. **Test.** [GitHub Actions](.github/workflows/ci.yaml) runs tests on a standard GitHub-hosted Linux runner. Cloud connections are mocked. The [former deployment](docs/guide.md#deployment) is archived.

## Run locally

Use Python 3.11 and the [included dataset](Notebooks/Visadataset.csv). This path requires no MongoDB or AWS credentials.

```sh
git clone https://github.com/bhattostiex007/MLOps_production_ready_project.git
cd MLOps_production_ready_project
conda create -n visa_env python=3.11 pip -y
conda activate visa_env
python -m pip install -r requirements.txt
python demo.py
```

Run these commands from the project root. To pin a specific trusted model, set `US_VISA_MODEL_FILE` to its path before starting the app.

```sh
python predict_csv.py --csv examples/prediction_cases.csv
python app.py
```

Open [localhost on port 8080](http://127.0.0.1:8080/). Run the offline tests with `python -m unittest discover -s test -v`.

[Local prediction options](docs/guide.md#local-predictions) · [Sample inputs](examples/prediction_cases.csv) · [Exploratory analysis](Notebooks/1_EDA_US_visa%20%281%29.ipynb) · [MIT license](LICENSE)
