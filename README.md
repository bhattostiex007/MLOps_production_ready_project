# US visa case prediction

The Python pipeline ingests case records from MongoDB and writes local CSVs. The notebooks explore the data and compare classifiers for the `Certified` and `Denied` outcomes. Full data validation, model training, evaluation, deployment and prediction are still pending in the application.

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

The tests use a simulated MongoDB client and temporary files to check ingestion, reproducible splits, package setup and file handling. They require no credentials.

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

## Run the notebooks

Select the Python 3.11 environment as the kernel and use `Notebooks/` as the working directory. The EDA and training notebooks read the local `Visadataset.csv`. The MongoDB demo requires the connection string and limits previews to five documents.

- [Exploratory analysis](Notebooks/1_EDA_US_visa%20%281%29.ipynb) examines the columns, distributions and case outcomes.
- [Feature engineering and model training](Notebooks/2_Feature_Engineering_and_Model_Training.ipynb) uses the same split as ingestion. Preprocessing and SMOTEENN are fitted inside each training fold. Three-fold cross-validation selects the model by mean accuracy. The final evaluation uses the reserved cases at their original class proportions. The notebook treats `Denied` as the positive class.

## Next stage

The next stage will define schema checks, missing-value limits and domain rules.
