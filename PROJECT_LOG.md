# PROJECT_LOG — Heart Failure ML Project
## Chronological Steps (11/20/2025)

This file is a literal work log of what was done, in order.

---

## 1. Dataset & Folder Setup

1. Chose dataset: **Heart Failure Clinical Records**.  
2. Created project root folder.  
3. Created subfolders (`data/`, `notebooks/`, `sql/`, etc.).  
4. Moved `heart_failure.csv` into `data/`.  
5. Opened the project folder in VS Code.  
6. Created `01_eda.ipynb` in `notebooks/`.  
7. Selected the virtual environment as the notebook kernel.

---

## 2. Environment Issues & Fix

8. Attempted to run:

       import pandas as pd

   → Kernel complained that `ipykernel` was required.

9. Confirmed `ipykernel` was installed globally, not inside the venv.  
10. Attempted PowerShell activation but hit execution policy restrictions.  
11. Workaround: installed `ipykernel` and `pandas` directly into the venv:

       .\.venv\Scripts\python.exe -m pip install ipykernel pandas

---

## 3. Data Load & Basic Inspection

12. Loaded CSV:

       healthcare_df = pd.read_csv("../data/heart_failure.csv")

13. Ran:

       healthcare_df.head()
       healthcare_df.describe()
       healthcare_df.info()
       healthcare_df.shape

14. Checked missing values:

       healthcare_df.isnull().sum()

15. Checked for duplicate rows:

       healthcare_df.duplicated().sum()

16. Checked dtypes:

       healthcare_df.dtypes

17. Verified target distribution:

       healthcare_df['DEATH_EVENT'].value_counts(normalize=True)

18. Noticed:
    - `age` was a float  
    - `ejection_fraction` stored as int but clinically acceptable (e.g., “35%” as 35)  

    Converted `age` to int:

       healthcare_df["age"] = healthcare_df["age"].astype(int)

---

## 4. Issues Identified via `.describe()`

19. From `.describe()`, identified five key issues:

    - **creatinine_phosphokinase**: extreme outliers (max ≈ 7861)  
    - **platelets**: very high max (≈ 850,000)  
    - **serum_creatinine**: wide range (0.5–9.4, normal ≈ 0.6–1.3)  
    - **time**: wide follow-up range (4–285 days, std ≈ 77) → potential leakage  
    - **DEATH_EVENT**: class imbalance (≈ 68% survived, 32% died)

---

## 5. Visualization of Problem Columns

20. Imported matplotlib:

       import matplotlib.pyplot as plt

21. Plotted histograms (one at a time in the notebook):

       plt.hist(healthcare_df['creatinine_phosphokinase'], bins=30)
       plt.hist(healthcare_df['platelets'], bins=30)
       plt.hist(healthcare_df['serum_creatinine'], bins=30)
       plt.hist(healthcare_df['time'], bins=30)
       plt.hist(healthcare_df['ejection_fraction'], bins=30)

22. Imported seaborn:

       import seaborn as sns

    Ran boxplots of each problem column against the target, with a markdown interpretation after each plot:

       sns.boxplot(x=healthcare_df['DEATH_EVENT'], y=healthcare_df['creatinine_phosphokinase'])
       sns.boxplot(x=healthcare_df['DEATH_EVENT'], y=healthcare_df['platelets'])
       sns.boxplot(x=healthcare_df['DEATH_EVENT'], y=healthcare_df['serum_creatinine'])
       sns.boxplot(x=healthcare_df['DEATH_EVENT'], y=healthcare_df['time'])
       sns.boxplot(x=healthcare_df['DEATH_EVENT'], y=healthcare_df['ejection_fraction'])

    Conclusions:
    - Outliers appear medically plausible, not obvious data entry errors.  
    - `time` clearly behaved like a leakage variable tied to the outcome.

---

## 6. Correlation & Feature Selection

23. Dropped `time` to avoid leakage and computed correlations:

       healthcare_df = healthcare_df.drop(columns=['time'])
       corr = healthcare_df.corr()
       sns.heatmap(corr)

24. Decided to **keep all remaining columns** as features.  
    Even though `serum_sodium`, `age`, `ejection_fraction`, and `serum_creatinine` had the strongest correlations with `DEATH_EVENT`, the rest were kept to preserve potential signal and to demonstrate complete EDA.

    Defined features and target:

       features = [
           "age",
           "anaemia",
           "creatinine_phosphokinase",
           "diabetes",
           "ejection_fraction",
           "high_blood_pressure",
           "platelets",
           "serum_creatinine",
           "serum_sodium",
           "sex",
           "smoking"
       ]

       X = healthcare_df[features]
       y = healthcare_df['DEATH_EVENT']

    (Train/test split code is in the notebook; split was 80/20 with `stratify=y`.)

---

## 7. Logistic Regression Model

25. Imported model components:

       from sklearn.pipeline import Pipeline
       from sklearn.preprocessing import StandardScaler
       from sklearn.linear_model import LogisticRegression

26. Created and fit a scaled logistic regression pipeline:

       hf_logreg_pipeline = Pipeline([
           ('scaler', StandardScaler()),
           ('clf', LogisticRegression(max_iter=1000))
       ])

       hf_logreg_pipeline.fit(X_train, y_train)

27. Imported accuracy:

       from sklearn.metrics import accuracy_score

28. Computed test accuracy:

       preds_logreg = hf_logreg_pipeline.predict(X_test)
       accuracy = accuracy_score(y_test, preds_logreg)
       accuracy

29. Imported confusion matrix:

       from sklearn.metrics import confusion_matrix

30. Computed confusion matrix:

       preds_logreg = hf_logreg_pipeline.predict(X_test)
       cm = confusion_matrix(y_test, preds_logreg)
       cm

31. Imported precision:

       from sklearn.metrics import precision_score

    Computed precision:

       precision = precision_score(y_test, preds_logreg)
       precision

32. Imported recall:

       from sklearn.metrics import recall_score

    Computed recall:

       recall = recall_score(y_test, preds_logreg)
       recall

33. Imported F1:

       from sklearn.metrics import f1_score

    Computed F1:

       f1 = f1_score(y_test, preds_logreg)
       f1

    Interpretation: accuracy ≈ 0.70, but recall for deaths was low. Logistic regression was not a good fit given the skewed features and small dataset.

---

## 8. Random Forest Model

34. Moved on to Random Forest:

       from sklearn.ensemble import RandomForestClassifier

       hf_rf_pipeline = Pipeline([
           ('clf', RandomForestClassifier(random_state=42))
       ])

       hf_rf_pipeline.fit(X_train, y_train)

35. Accuracy:

       preds_rf = hf_rf_pipeline.predict(X_test)
       accuracy = accuracy_score(y_test, preds_rf)
       accuracy

36. Confusion matrix:

       cm = confusion_matrix(y_test, preds_rf)
       cm

37. Precision:

       precision = precision_score(y_test, preds_rf)
       precision

38. Recall:

       recall = recall_score(y_test, preds_rf)
       recall

39. F1:

       f1 = f1_score(y_test, preds_rf)
       f1

Result: Random Forest produced **very similar metrics** to logistic regression on this small dataset.

---

## 9. XGBoost Model

40. Imported and configured XGBoost:

       from xgboost import XGBClassifier

       hf_xgb_pipeline = Pipeline([
           ('clf', XGBClassifier(
               eval_metric='logloss',   # required to suppress warnings
               random_state=42,
               n_estimators=200,
               learning_rate=0.5,
               max_depth=3
           ))
       ])

       hf_xgb_pipeline.fit(X_train, y_train)

    Computed predictions and metrics:

       preds_xgb = hf_xgb_pipeline.predict(X_test)

       accuracy = accuracy_score(y_test, preds_xgb)
       cm = confusion_matrix(y_test, preds_xgb)
       precision = precision_score(y_test, preds_xgb)
       recall = recall_score(y_test, preds_xgb)
       f1 = f1_score(y_test, preds_xgb)

       accuracy, cm, precision, recall, f1

Result: Accuracy ≈ 0.717, precision ≈ 0.563, recall ≈ 0.474, F1 ≈ 0.514 → best model so far.

---

## 10. Feature Importance (XGBoost)

41. Inspected feature importance:

       importances = hf_xgb_pipeline.named_steps['clf'].feature_importances_
       feature_importances = pd.Series(importances, index=features).sort_values(ascending=False)
       feature_importances

Top features: `serum_creatinine`, `ejection_fraction`, `serum_sodium`, `high_blood_pressure`, etc.

---

## 11. Finalization

42. Created an updated CSV of the cleaned data for potential reuse.  
43. Decided **not** to use SQL or Tableau for this dataset because:
    - Only 299 rows
    - Data was relatively clean
    - Value for SQL/Tableau is higher on larger, messier datasets

44. Uploaded the project to GitHub.

---

End of project log.