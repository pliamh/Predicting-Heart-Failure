# Heart Failure Clinical Records — Machine Learning Mini Project

This project uses the **Heart Failure Clinical Records** dataset to build and evaluate machine learning models that predict patient mortality (`DEATH_EVENT`). The goal is not to produce a clinically deployable model, but to demonstrate an end-to-end workflow that an entry-level data scientist would be expected to handle:

- Environment setup and debugging in VS Code with a virtual environment  
- Data loading, cleaning, and exploratory data analysis (EDA)  
- Sensible treatment of target leakage and class imbalance  
- Training and comparing multiple models (Logistic Regression, Random Forest, XGBoost)  
- Interpreting metrics beyond accuracy (precision, recall, F1, confusion matrix)  
- Inspecting feature importance to understand model behavior  

A detailed chronological **work log** is in `PROJECT_LOG.md`.

---

## 1. Dataset

- **Name:** Heart Failure Clinical Records (Kaggle)  
- **Rows:** 299 patients  
- **Target:** `DEATH_EVENT`  
  - 0 = patient survived  
  - 1 = patient died  
- **Features used for modeling:**
  - `age`
  - `anaemia`
  - `creatinine_phosphokinase`
  - `diabetes`
  - `ejection_fraction`
  - `high_blood_pressure`
  - `platelets`
  - `serum_creatinine`
  - `serum_sodium`
  - `sex`
  - `smoking`

**Important:** The original dataset also contains `time` (follow-up days).  
This column is **explicitly dropped** before modeling to avoid **target leakage** (patients who die tend to have shorter follow-up, so including `time` would let the model cheat).

---

## 2. Project Structure

The project is organized as:

    Predicting Heart Failure/
    ├── data/
    │   └── heart_failure.csv
    ├── notebooks/
    │   └── 01_eda.ipynb
    ├── sql/                  (created but not used in this version)
    ├── models/               (optional, reserved for future exports)
    ├── output/
    │   └── cleaned_heart_failure.csv  (optional final data export)
    ├── README.md
    └── PROJECT_LOG.md

Only the **Python / Jupyter** workflow is implemented for this dataset.  
SQL and Tableau are explicitly left as *future work* because the dataset is small and relatively clean.

---

## 3. Environment & Tools

- **Language:** Python (3.12 in a virtual environment)  
- **IDE:** VS Code with Jupyter notebook support  
- **Core libraries:**
  - Data: `pandas`, `numpy`
  - Plots: `matplotlib`, `seaborn`
  - ML: `scikit-learn`, `xgboost`

Key environment note:  
The notebook kernel initially failed because `ipykernel` and `pandas` were installed **globally**, not inside the venv. The fix was to install them directly into the venv using:

    .\.venv\Scripts\python.exe -m pip install ipykernel pandas

More environment details live in `PROJECT_LOG.md`.

---

## 4. Data Cleaning & EDA (Summary)

The EDA steps (full details in `PROJECT_LOG.md` and `01_eda.ipynb`) included:

- Loading the CSV into a DataFrame and inspecting it with:
  - `head()`, `describe()`, `info()`, `shape`
- Checking for:
  - Missing values (`isnull().sum()`)
  - Duplicated rows (`duplicated().sum()`)
  - Data types (`dtypes`)
- Fixing obvious issues:
  - `age` was stored as `float` → converted to integer with:
  
        healthcare_df["age"] = healthcare_df["age"].astype(int)

- Using `.describe()` and histograms to identify:
  - Extreme outliers in `creatinine_phosphokinase`
  - Very wide ranges in `platelets` and `serum_creatinine`
  - Wide spread of `time` (follow-up days), which risks leakage
  - Class imbalance in `DEATH_EVENT` (~68% survived, ~32% died)

For a subset of numeric features (`creatinine_phosphokinase`, `platelets`, `serum_creatinine`, `time`, `ejection_fraction`), histograms and boxplots were used to inspect distributions and their relationship to the target.

After reviewing the plots, the decision was:

- **Keep all medical measurements**, even if skewed and noisy  
- **Drop `time`** before modeling (leakage)  
- Handle skew primarily via model choice (tree-based and XGBoost) rather than aggressive preprocessing on this small dataset

---

## 5. Modeling Workflow

### 5.1 Feature / Target Definition

After dropping `time`, the feature matrix `X` and target vector `y` were defined as:

- `X`: all columns except `time` and `DEATH_EVENT`
- `y`: `DEATH_EVENT`

Train/test split:

- 80% train, 20% test  
- `stratify=y` to preserve the 68%/32% class balance

### 5.2 Models Trained

Three models were built and evaluated:

1. **Logistic Regression** (with standardization)  
   - Pipeline:
     
         StandardScaler() → LogisticRegression(max_iter=1000)

2. **Random Forest Classifier**  
   - Pipeline:
     
         RandomForestClassifier(random_state=42)

3. **XGBoost Classifier**  
   - Pipeline:
     
         XGBClassifier(
             eval_metric='logloss',
             random_state=42,
             n_estimators=200,
             learning_rate=0.5,
             max_depth=3
         )

### 5.3 Evaluation Metrics

For each model, the following metrics were computed **on the test set**:

- Accuracy  
- Confusion matrix  
- Precision (for `DEATH_EVENT = 1`)  
- Recall (for `DEATH_EVENT = 1`)  
- F1-score (for `DEATH_EVENT = 1`)

This is necessary because the dataset is **imbalanced**; accuracy alone is misleading.

---

## 6. Results

### 6.1 Metric Comparison

Approximate test results:

| Metric    | Logistic Regression | Random Forest | XGBoost |
|----------|----------------------|---------------|---------|
| Accuracy | 0.700                | 0.700         | **0.717** |
| Precision (death) | 0.538      | 0.538         | **0.563** |
| Recall (death)    | 0.368      | 0.368         | **0.474** |
| F1 (death)        | 0.437      | 0.437         | **0.514** |

**Interpretation:**

- Logistic Regression and Random Forest achieve about 0.70 accuracy, which is only slightly better than the naive baseline (~0.68 accuracy by predicting “everyone survives”).  
- Both baseline models have **poor recall** on the death class and **miss most deaths**.  
- XGBoost performs best on **every metric**, with a clear improvement in recall and F1-score.

### 6.2 XGBoost Confusion Matrix

For XGBoost, the confusion matrix (rows = actual, columns = predicted) is:

- Actual 0 / Pred 0 (TN): 34  
- Actual 0 / Pred 1 (FP): 7  
- Actual 1 / Pred 0 (FN): 10  
- Actual 1 / Pred 1 (TP): 9  

This means XGBoost:

- Correctly identifies more deaths than the other models  
- Still misses some high-risk patients (10 false negatives)  
- Has a precision of ~0.56 when it predicts death

Overall: **good enough for learning and portfolio purposes**, not acceptable for real clinical deployment.

---

## 7. XGBoost Feature Importance

XGBoost’s feature importances (approximate values):

- `serum_creatinine`   ≈ 0.186  
- `ejection_fraction`  ≈ 0.167  
- `serum_sodium`       ≈ 0.089  
- `high_blood_pressure`≈ 0.079  
- `smoking`            ≈ 0.078  
- `sex`                ≈ 0.075  
- `age`                ≈ 0.074  
- `platelets`          ≈ 0.074  
- `creatinine_phosphokinase` ≈ 0.072  
- `anaemia`            ≈ 0.061  
- `diabetes`           ≈ 0.046  

**Clinical interpretation:**

- **Kidney function** (`serum_creatinine`) and **cardiac pumping efficiency** (`ejection_fraction`) are the most predictive features, which matches medical expectations.  
- `serum_sodium` also contributes meaningful risk information.  
- Classical risk factors (`high_blood_pressure`, `smoking`, `age`, `sex`) add moderate signal.  
- `platelets`, `creatinine_phosphokinase`, `anaemia`, and `diabetes` carry weaker but non-zero importance; in such a small dataset, dropping them risks throwing away useful signal.

---

## 8. Limitations

- **Small sample size** (299 patients) makes it easy to overfit and hard to achieve high performance.  
- Limited set of features; no medications, vitals, or longitudinal data.  
- Class imbalance (only ~32% deaths).  
- No calibration or threshold optimization was attempted.  
- Neural networks were intentionally **not** used; they would overfit badly with this sample size and add complexity without benefit.

---

## 9. Process Documentation

A detailed, step-by-step record of everything that was done (including environment fixes, exact code patterns, and modeling order) is provided in:

    PROJECT_LOG.md

This file is meant as an internal work log and a way for reviewers to see how the project was actually built over time.

---