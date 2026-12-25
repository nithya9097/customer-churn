# Customer churn prediction and retention analytics

A telecom team can make 141 calls. Which accounts should it review first? Build a model that ranks customer accounts, compare it with a random shortlist, and explain one prediction to the team.

Start with steps 1–5 for a working dashboard. Steps 6–10 explain the predictions, scoring files, the API, tests and the optional Docker setup. The code runs locally on a CPU. You need an internet connection to install packages. No API key, paid service or separate database server is required.

## 1. Open the project

Download and extract the ZIP. In VS Code choose **File → Open Folder** and select the inner `customer-churn` folder containing `train.py`. Choose **Terminal → New Terminal** and select PowerShell. Install 64-bit [Python 3.12](https://www.python.org/downloads/windows/) if needed.

```powershell
Get-Location
Get-ChildItem
py -3.12 --version
```

The terminal should list `train.py`, `app.py` and `requirements.txt`. If you see only a folder named `customer-churn`, run `Set-Location .\customer-churn` first.

### Folder structure

```text
customer-churn/
  README.md                    This walkthrough
  requirements.txt             Package versions
  .gitignore                   Local files excluded from Git
  .dockerignore                Files excluded from Docker builds
  Dockerfile                   Optional container build
  .streamlit/
    config.toml                Dashboard appearance
  data/
    Telco-Customer-Churn.csv   Original IBM sample
    LICENSE.txt                License from the IBM repository
  examples/
    customer.json              Input for one prediction
    customers.csv              Five rows for batch scoring
  src/
    __init__.py                Marks src as a Python package
    data.py                    Input rules, cleaning, features
    model.py                   Three classifiers, K-Means, metrics
    scoring.py                 Predictions, SHAP, suggested actions
  sql/
    analysis.sql               Four SQLite queries
  tests/
    test_churn.py              Automated checks
  explore.py                   Create the database and EDA reports
  train.py                     Train, validate and evaluate
  predict.py                   Score JSON or CSV from a terminal
  app.py                       Streamlit dashboard
  api.py                       FastAPI endpoints
  artifacts/                   Created by training
    churn.joblib               Model, transforms and cluster settings
  reports/                     Created as you run the scripts
    churn.sqlite               Clean table called customers
    summary.csv                Customer totals and churn
    contracts.csv              Churn by contract type
    tenure.csv                 Churn by length of service
    internet.csv               Churn by internet type
    validation.csv             Model comparison
    metrics.json               Threshold and test metrics
    segments.csv               K-Means summaries
    test_predictions.csv       Scored test customers and actual outcomes
    scored.csv                 Default batch prediction output
```

If you want to write the code yourself, create the folders and files above in VS Code using the source guide. Skip `artifacts/` and `reports/`. Python creates those folders. Keep the file names and capitalization exactly as shown.

## 2. Set up Python

Create a virtual environment. This puts the project's packages in a dedicated folder. Run each line from the project root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Use **Ctrl+Shift+P → Python: Select Interpreter** in VS Code and select `.venv\Scripts\python.exe` when the Python extension is installed. The commands below call the virtual environment directly, so PowerShell activation is optional. You can close and reopen the terminal without reinstalling.

If `py` is unavailable but `python --version` shows 3.12, use `python -m venv .venv` for the first line. On Linux with Python 3.12 use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python` throughout.

## 3. Understand the dataset and run SQL

The original [IBM Telco Customer Churn CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) is included unchanged. The [IBM project](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d) supplies the accompanying license. The two example files are small extracts prepared for this project.

One row represents one customer. **Churn** is the outcome. `Yes` becomes 1 and `No` becomes 0. Predicting this outcome is a binary classification task. The data is a historical snapshot with no individual observation dates. Use it to practise ranking and classification. A forecast for a specific future month needs time-stamped data.

```powershell
.\.venv\Scripts\python.exe explore.py
```

Expect **7,043 rows**, **21 original columns**, **0 duplicate IDs** and **11 blank totals**. The SQL summary should show **1,869 churners** and **26.54% churn**. Open `reports/contracts.csv` and compare the groups.

| Contract | Customers | Churned | Churn rate |
| --- | ---: | ---: | ---: |
| Month-to-month | 3,875 | 1,655 | 42.71% |
| One year | 1,473 | 166 | 11.27% |
| Two year | 1,695 | 48 | 2.83% |

The month-to-month group has higher observed churn. Customers who already expect to stay might prefer longer contracts. Test a plan review with a randomized comparison before claiming a retention benefit.

### What the cleaning code does

- Load the CSV with pandas. Verify that IDs are unique and the target contains both Yes and No.
- Treat a blank `TotalCharges` as zero only for the 11 accounts at zero months of service. This is an explicit assumption about unbilled accounts. Flag other blanks for review.
- Keep 15 plan, service and billing inputs. Exclude `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents` and `Churn` from model inputs. The ID stays available for joining results. The excluded demographics are unnecessary for this demonstration. Their exclusion alone cannot establish fairness.
- Count six optional internet services as `AddonCount`. Set `NewCustomer` to 1 for tenure below six months. Both features can be computed for a single account at scoring time.
- Write a clean SQLite table. The script splits `sql/analysis.sql` at each named query and writes the results as separate CSVs. With 0 and 1 labels, `AVG(Churn) * 100` gives the churn percentage.

**Try it.** Open `reports/churn.sqlite` in any SQLite client and run the following query. You can also add the query to the bottom of `sql/analysis.sql` with its name comment and rerun `explore.py`.

```sql
-- name: payment
SELECT PaymentMethod, COUNT(*) AS customers,
       ROUND(AVG(Churn) * 100, 2) AS churn_pct
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_pct DESC;
```

## 4. Train and evaluate the models

```powershell
.\.venv\Scripts\python.exe train.py
```

The script saves the winning pipeline and prints a JSON report. On the reference run the winner was **XGBoost**. The outputs may vary slightly across platforms. The scripts always use the model and threshold selected on your run.

### Follow the training flow

1. **Split the customers.** The training set has 4,225 customers. Validation and testing have 1,409 each. Stratification keeps churn proportions similar, and seed 42 makes the split reproducible.
2. **Prepare the predictors.** Fit scaling and one-hot encoding on training rows. Scaling puts numeric fields on comparable scales. One-hot encoding turns categories such as contract type into numeric indicators. Save the transforms in the same pipeline as the classifier.
3. **Compare three models.** Logistic regression gives a simple baseline. Random forest combines decision trees. XGBoost adds trees in sequence to improve earlier predictions. Rank by validation average precision, which rewards placing churners near the top across different cutoffs.
4. **Choose the cutoff.** Search the validation precision-recall curve for the highest F1 score. F1 balances precision and recall. This is a learning choice. A business team could instead use the cost of a call, a missed churner or a fixed capacity.
5. **Fit four segments.** K-Means groups training customers using scaled tenure, monthly charges and add-on count. Four groups are a design choice for easy comparison. Group numbers follow average tenure. No churn labels enter K-Means.
6. **Evaluate once.** Freeze the winning model and threshold. Use the untouched test rows to estimate performance. Keep the same trained pipeline for the app, API and command line. Changing models after seeing test results calls for a new holdout.

### Reference results

| Candidate | Validation average precision | Validation ROC AUC |
| --- | ---: | ---: |
| XGBoost | 0.6440 | 0.8379 |
| Logistic regression | 0.6428 | 0.8385 |
| Random forest | 0.6358 | 0.8358 |

The winning margin was small. Logistic regression was competitive and had the highest validation ROC AUC. Deciding the selection metric beforehand keeps the comparison consistent.

| Test measure | Result | How to explain it |
| --- | ---: | --- |
| ROC AUC | 0.842 | How often a churner ranks above a customer who stayed, allowing half credit for ties |
| Average precision | 0.658 | Precision across increasing levels of recall, compared with a baseline near 0.265 |
| Review threshold | 35.45% | The rounded validation cutoff for a review flag |
| Precision | 56.63% | 269 of 475 flagged accounts actually churned |
| Recall | 71.93% | 269 of 374 churners were flagged |
| F1 | 0.634 | Harmonic mean of precision and recall |
| Accuracy | 77.93% | 1,098 of 1,409 classifications were correct |
| Brier score | 0.136 | Mean squared error of probability estimates, where lower is better |

A model that always predicts “stayed” gets about 73.46% accuracy here and misses every churner. This explains why you should also report recall, precision and lift.

| Actual outcome | Flagged for review | Routine |
| --- | ---: | ---: |
| Churned | 269 true positives | 105 false negatives |
| Stayed | 206 false positives | 829 true negatives |

## 5. Explore the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [the local dashboard](http://localhost:8501) while the command is running. Keep the terminal open. Use a second terminal in the same project folder for later commands, or press **Ctrl+C** to stop the app.

- **Overview** shows the test metrics, validation results, risk groups and segments. Set the call budget to 141. The reference run finds 107 churners in those 141 accounts. A random selection would contain about 37 on average.
- **Score a customer** starts with the sample account. Change the contract and watch the score and SHAP chart. This shows model sensitivity. It cannot establish what would happen if the customer actually changed plans.
- **Batch scoring** opens a five-customer template. Download it, edit a copy, upload it and save the ranked results.

The top 10% had 75.89% observed churn, versus 26.54% overall on the test set. Dividing these rates gives **2.86× lift**. A fixed list of 141 customers is different from the 475 people flagged by the F1 threshold. The list uses a call budget. The flag uses a score cutoff.

## 6. Explain one prediction

```powershell
.\.venv\Scripts\python.exe predict.py
```

The command reads `examples/customer.json`. This customer has a month-to-month contract, two months of service and monthly charges of 70.70. Expect about **61.4%** on the reference run, a review flag and Group 2. Treat the score as a model estimate. Its calibration for a new company is unknown.

Read the `explanation` field. SHAP shows how each input moved the prediction relative to the model baseline. The code adds the contributions for all one-hot columns belonging to the same input. Positive values push the prediction up and negative values push it down. XGBoost and logistic regression contributions are in log-odds. A contribution of 0.5 does not mean 50 percentage points. The random forest explanation uses probability units.

For this example, contract and short tenure raise the score. The suggestion to check onboarding and first-bill questions comes from a rule in `next_action`. These suggestions are hypotheses to test. The model has no evidence about which intervention will retain a customer.

## 7. Score your own CSV

```powershell
.\.venv\Scripts\python.exe predict.py --csv examples/customers.csv --output reports/scored.csv
Get-Content .\reports\scored.csv
```

The example produces five predictions and two review flags in the reference run. The terminal output CSV preserves input order. The dashboard orders results by risk. For a custom file, copy `examples/customers.csv`, keep its headers and replace the five rows. Use the path to your copy after `--csv`. Quote paths that contain spaces.

### Input dictionary

| Fields | Allowed values |
| --- | --- |
| `tenure` | Whole months from 0 to 72, matching the sample range |
| `MonthlyCharges`, `TotalCharges` | Nonnegative numbers in the same billing units as the sample. In a CSV only, blank total is allowed at month zero |
| `Contract` | Month-to-month, One year, Two year |
| `PaymentMethod` | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| `PaperlessBilling`, `PhoneService` | Yes or No |
| `MultipleLines` | Yes or No with phone service, otherwise No phone service |
| `InternetService` | DSL, Fiber optic or No |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Yes or No with internet, otherwise No internet service for all six |
| `customerID` | Optional in a CSV. When absent the output uses the CSV row number. Omit from a JSON request |

All 15 model inputs are required. CSV scoring ignores other columns, including `Churn`. The API accepts exactly the 15 fields. One invalid row stops the batch and reports the first problem. An unrelated customer dataset needs a real mapping to these fields or a retrained model. Inventing missing services will distort the score.

## 8. Run the FastAPI service

In a terminal opened in the project folder, start the local server.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Visit [API documentation](http://127.0.0.1:8000/docs). Expand **POST /predict**, select **Try it out** and then **Execute**. An example request is already filled in. A successful response contains `churn_score`, `review`, `segment`, `suggested_action`, `model`, `threshold` and `explanation`.

To call it from another PowerShell terminal, run these lines from the project folder.

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
$body = Get-Content .\examples\customer.json -Raw
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/predict' -ContentType 'application/json' -Body $body
```

Stop the server with **Ctrl+C**. Restart it after retraining because it caches the loaded model. This is a local demonstration. Use sample data, keep the service private and load only models you train yourself.

## 9. Test the project

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Expect **8 passed** with the included data. The tests train in a temporary folder. They check source counts, blanks, invalid fields, selection, agreement between scoring paths, SHAP arithmetic, API responses and CSV handling. Some checks depend on the exact IBM sample, so update those expectations when replacing the training data.

### Common problems

| Symptom | What to do |
| --- | --- |
| `py` is unrecognized | Check `python --version`. Use 64-bit Python 3.12 and reopen the terminal after installation |
| PowerShell blocks activation | Use the full `.\.venv\Scripts\python.exe` commands in this guide. They require no activation |
| Cannot open `train.py` | Use `Get-Location` and `Get-ChildItem` to find the folder containing the file |
| Module missing | Install requirements with the same virtual environment executable used to run the script |
| Model missing or HTTP 503 | Run `train.py` to completion, then relaunch the app or API |
| CSV error or HTTP 422 | Compare the input with the example and check spelling, categories, counts and service combinations |
| Port already in use | Stop the previous process with Ctrl+C or use another port and open its matching URL |
| Dashboard and API disagree | Restart both after training. Compare the exact same inputs with the same saved model |

## 10. Optional Docker API run

With Docker Desktop running in Linux container mode, build from the folder containing `Dockerfile`. This image serves the API only; it does not train a model or run the dashboard. First train locally as described above and ensure `artifacts/churn.joblib` exists. Use only a trusted model artifact.

```powershell
docker build -t customer-churn .
docker run --rm -p 127.0.0.1:8000:8000 customer-churn
```

The image runs as a non-root user and excludes the training data and reports. Run the dashboard locally using the earlier Streamlit instructions. The API has no application-level authentication; keep this example bound to localhost unless suitable access controls are added.

## 11. Turn the work into a portfolio project

**What to show in a demo.** Start with the contract query, explain the class imbalance, compare the three models, and set a 141-call limit in the dashboard. Show one prediction and discuss why SHAP contributions cannot prove causation. Explain the cost of false positives and missed churners.

**An honest project result.** On 1,409 held-out IBM sample accounts, the model ranked 107 churners in the highest-risk 141 accounts. That group had 2.86 times the average churn rate. No outreach campaign was run, so the project cannot claim a reduction in churn or an amount of revenue saved.

**What would come next.** For a real service, define a prediction date and a future churn window. Collect dated snapshots, keep only information available at prediction time and evaluate on later months. Check performance and calibration across customer groups. Measure any effect of outreach with a randomized control group.
