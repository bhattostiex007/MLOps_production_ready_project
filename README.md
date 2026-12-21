# US visa case prediction

The Python pipeline ingests case records from MongoDB and writes local CSVs. It can compare two batches for feature drift using Evidently. The notebooks explore the data and compare classifiers for the `Certified` and `Denied` outcomes. Full data validation, model training, evaluation, deployment and prediction are still pending in the application.

## Set up the project

Use Python 3.11. Run these commands from the repository root in a Conda-enabled terminal. If you already have a `visa_env` environment, skip the first command.

```powershell
conda create --name visa_env python=3.11 pip
conda activate visa_env
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file includes the editable installation of `us_visa`. Import the training pipeline from `us_visa.pipeline.training_pipeline`. Drift reporting was tested with Evidently 0.7.23, pandas 2.3.3, Plotly 5.24.1 and NumPy 2.4.6. Restart any open notebook kernels after changing these dependencies.

## Test offline

```powershell
python -m unittest discover -s test -v
```

The tests use a simulated MongoDB client, temporary files and real Evidently reports on synthetic data. They require no credentials.

## Run ingestion with MongoDB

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

Every run creates its own directory under `artifact/` with a timestamp and a unique suffix.

```text
artifact/<run>/data_ingestion/
├── feature_store/usvisa.csv
└── ingested/
    ├── train.csv
    └── test.csv
```

The export removes MongoDB's `_id` and treats the string `na` as missing. An empty collection stops ingestion. A missing or duplicate `case_id` or a missing `case_status` stops the split so the two sets cannot share a case. The pipeline warns about negative employee counts and retains those rows for review.

The split sorts by case ID, uses seed 42 and stratifies by outcome. The included dataset has 25,480 rows, yielding 20,384 training cases and 5,096 test cases.

## Check feature drift

Choose a fixed reference batch that represents the data used to develop the model. Compare it with a later batch collected under the same sampling rules. A random split of a single snapshot can check the mechanics, but it cannot establish whether inputs changed over time.

### Compare two local CSVs

Use both flags to run offline. This PowerShell example compares the included CSV with the latest feature store export. It requires at least one completed ingestion run.

```powershell
$batch = Get-ChildItem -Path '.\artifact\*\data_ingestion\feature_store\usvisa.csv' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
python demo.py --reference .\Notebooks\Visadataset.csv --current $batch.FullName
```

You can pass any two local snapshot paths. Two exports of the same records should produce zero drift. To monitor new cases, supply a CSV containing just the new batch. Comparing cumulative snapshots can dilute changes when many rows overlap.

### Compare after ingestion

Use only `--reference` to read MongoDB and compare the entire new feature store export with a baseline. Omit both flags to run ingestion alone.

```powershell
python demo.py --reference .\Notebooks\Visadataset.csv
```

In Python, call `pipeline.run_pipeline(reference_path=baseline_path)`. The method still returns the ingestion artifact. Read `pipeline.data_drift_artifact` for the decision, affected features and report paths.

### Interpret the reports

Each comparison writes two files under `artifact/<run>/data_validation/drift_report/`.

| File | Contents |
| --- | --- |
| `report.html` | Interactive Evidently charts and tests for the two batches |
| `report.yaml` | Input paths, row counts, dataset decision, drift share and per-feature methods, thresholds, scores and decisions |

The check uses three numerical and seven categorical inputs listed in [the project constants](us_visa/constants/__init__.py). It excludes `case_id` and `case_status`, so the current batch can be unlabeled. The comparison stops if a required feature is missing, entirely null or contains invalid numerical values.

The [Evidently data drift preset](https://docs.evidentlyai.com/metrics/preset_data_drift) chooses a statistical method for each feature. Review individual flags even when the dataset flag is false. By default, five or more of the ten features must drift to trigger the dataset flag. Adjust `DRIFT_SHARE_THRESHOLD` to change this policy. A flag calls for investigation. It does not automatically reject a batch or trigger retraining.

## Run the notebooks

Select the Python 3.11 environment as the kernel and use `Notebooks/` as the working directory. The EDA and training notebooks read the local `Visadataset.csv`. The MongoDB demo requires the connection string and limits previews to five documents.

- [Exploratory analysis](Notebooks/1_EDA_US_visa%20%281%29.ipynb) examines the columns, distributions and case outcomes.
- [Feature engineering and model training](Notebooks/2_Feature_Engineering_and_Model_Training.ipynb) uses the same split as ingestion. Preprocessing and SMOTEENN are fitted inside each training fold. Three-fold cross-validation selects the model by mean accuracy. The final evaluation uses the reserved cases at their original class proportions. The notebook treats `Denied` as the positive class.

## Next stage

The next stage will define schema checks, missing-value limits, domain rules and the policy for acting on drift. The current report alone does not establish data quality or a change in model accuracy.


