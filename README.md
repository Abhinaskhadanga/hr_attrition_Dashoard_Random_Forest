# PeopleLens | HR employee attrition dashboard

This four-page Streamlit app uses the supplied random forest and the preprocessing steps from `DS6_RandomForest_Tree.ipynb`. It runs on **Python 3.12** with scikit-learn **1.4.2**, the version recorded in both pickle files.

**Model limitation.** The model identified 3 of 39 departures on the original test set. Use it for exploration and voluntary support conversations. A low score can miss a departure. Avoid using scores to make hiring, promotion, pay or termination decisions. The model uses age, gender and marital status. Review subgroup performance, fairness and calibration on appropriate independent data before operational use.

## Run locally on Windows

1. Extract the ZIP. Open Anaconda PowerShell Prompt in the folder containing `app.py`.
2. Run the following commands. If you already have a Python 3.12 environment called `attrition`, start with the second command.

```powershell
conda create -n attrition python=3.12 -y
conda activate attrition
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

3. Open [localhost:8501](http://localhost:8501) if the browser does not open automatically. Press Ctrl+C in the terminal to stop the server.

Keep the space between `3.12` and `-y`. For a later run, activate the same environment and launch Streamlit again.

### Without Conda

On Windows with the Python launcher, run these commands from the extracted folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use a Python 3.12 virtual environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Recommended GitHub layout

Place the extracted contents at the root of one private repository. Preserve capitalization and the hidden configuration folder.

| Path | Purpose |
| --- | --- |
| `app.py` | Entry point, four pages, validation and scoring |
| `requirements.txt` | Pinned application and numerical dependencies |
| `HR.csv` | Original 1,470 records for the dashboard, preprocessing fit and test split |
| `preprocessor_tree.pkl` | Original unfitted scikit-learn ColumnTransformer |
| `random_forest_model.pkl` | Original fitted classifier |
| `.streamlit/config.toml` | Theme, upload size and error display |
| `sample_batch.csv` | Two synthetic profiles for checking deployment |
| `tests/test_app.py` | Automated model and UI checks |
| `.gitattributes` and `.gitignore` | Protect binary files and exclude local environments, secrets and extra CSV files |
| `README.md` | Run and deployment instructions |

The notebook is only needed for studying the original training code. Keep it outside the deployment repository. No API key is required.

## Deploy on Streamlit Community Cloud

1. Create a **private GitHub repository** for this project. Commit the extracted files listed above, including both pickle files. Check that `app.py` and `requirements.txt` appear together in the repository root.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub. Grant access to this repository when prompted.
3. Click **Create app**, choose **Yup, I have an app**, select the repository and branch (usually `main`), and set the main file path to `app.py`.
4. Open **Advanced settings**, choose **Python 3.12**, save, then click **Deploy**.
5. Before working with any sensitive data, review **Settings → Sharing** and choose **Only specific people can view this app**. Keep the repository private as well. Use an environment approved for employee data. The app relies on host access controls and has no built-in sign-in.
6. Open the deployed URL and run the checks below. If a build fails, review Cloud logs, the selected Python version and file names.

See the official [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).

## Verify the installation

- **Executive overview** starts with 1,470 employees, 237 departures (16.1%) and 1,233 active employees. Sales alone has 446 employees and 92 departures. Reset the filters to restore the full dataset. Monthly income uses the source units because the CSV specifies no currency.
- **Individual predictor** starts with a synthetic profile. Submit the defaults to see Low Risk and approximately 4.75%.
- **Batch prediction** accepts `sample_batch.csv`. The high-risk view contains record 2. Select **All records** to see both. The full CSV download preserves input order and includes approximately 4.75% and 67.80%.
- **Model insights** reports the validation metrics below. Switch between 30 original inputs and 51 encoded features.

Run the included tests from the repository root in the activated environment.

```bash
python -m unittest discover -s tests -v
```

One test trains a temporary comparison forest to verify the original tree splits and leaf values. The application itself never trains a new forest. Streamlit can print informational runtime warnings when the tests run outside its server.

## How the original pipeline is reproduced

1. Read `HR.csv` in its original row order. Drop `EmployeeCount`, `EmployeeNumber`, `Over18` and `StandardHours`. Separate `Attrition` as the target. The exact 30 input headers are in `sample_batch.csv`.
2. Reproduce the notebook's unstratified `train_test_split(test_size=0.2, random_state=42)`. Fit the supplied unfitted transformer on the same 1,176 training rows. The other 294 rows remain held out. Dashboard filters and uploads never affect the fitted pipeline.
3. The categorical branch uses most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")` with no category dropped. In order, the seven fields are `BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus` and `OverTime`. They occupy the first 28 columns.
4. The numeric branch imputes training medians and applies `StandardScaler` to the other 23 predictors in their original relative order. The **Training and evaluation details** section lists all 51 positions from the fitted transformer.
5. `LabelEncoder` maps No to 0 and Yes to 1. The score is 100 times the forest's probability for Yes. The model predicts Yes above 50%. An exact tie goes to No. These scores have no separately validated calibration or explicit prediction horizon.

The app checks the original file fingerprints before loading either pickle. It accepts LF or CRLF line endings and an optional UTF-8 BOM for the reference CSV. Keep the original files unchanged. Replacing or reordering the dataset would change the preprocessing fit. Use the batch page for new records. Only load trusted pickle files.

### Holdout results

| Metric for the original split | Result |
| --- | ---: |
| Accuracy | 87.41% |
| Precision for Yes | 75.00% |
| Recall for Yes | 7.69% |
| F1 for Yes | 13.95% |

| Actual outcome | Predicted No | Predicted Yes |
| --- | ---: | ---: |
| No | 254 | 1 |
| Yes | 36 | 3 |

The forest correctly classified 257 of 294 records. Predicting No for everyone would classify 255 correctly. Feature importance measures how the forest used each input and cannot establish a cause for any departure.

## CSV rules and data handling

- Use a UTF-8 comma-separated file with one header row. The limits are 10 MB, 10,000 records and 100 columns. The batch page lists allowed values and numeric ranges.
- Include all 30 input headers in any order. Extra fields, including an existing `Attrition` column, remain outside the model. Leave out names and unnecessary identifiers. The app trims whitespace and matches recognized casing for scoring.
- Missing cells use the fitted imputers. Unknown categories receive zero indicators for that field. Review warnings. Entirely blank profiles, malformed rows, duplicate or missing headers, invalid integers and out-of-range numbers require correction.
- The output columns are `Predicted_Attrition` (Yes or No) and `Attrition_Probability (%)` (unrounded). Remove previous output columns before uploading again. The export preserves original cell values, including blanks. For spreadsheet safety, formula-like text is prefixed with an apostrophe.
- The app caches the reference dataset and model resources. It processes uploaded data in server memory without calling a shared upload cache or writing the upload to disk. Limit access to exported files and keep employee uploads and results out of GitHub.
