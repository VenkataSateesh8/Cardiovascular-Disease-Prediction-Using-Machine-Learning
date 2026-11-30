# ❤️ Cardiovascular Disease Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on analyzing patient health and lifestyle information and building machine learning classification models to predict whether a person has cardiovascular disease or not.

The project follows an end-to-end machine learning workflow:

**Data Collection → Data Cleaning → Exploratory Data Analysis (EDA) → Feature Engineering → Feature Selection → Data Preprocessing → Model Building → Hyperparameter Tuning → Model Evaluation → Deployment**

The main objective is to compare multiple classification algorithms and identify the model with the highest **Recall** on the test dataset.

---

## 🎯 Problem Statement

Cardiovascular disease is a major health concern, and identifying individuals who may have cardiovascular disease can support early risk assessment.

The objective of this project is to analyze patient health and lifestyle factors associated with cardiovascular disease and develop machine learning classification models to predict whether a patient has cardiovascular disease or not.

Multiple classification algorithms are implemented and compared using Recall as the primary evaluation metric.

---

## 📂 Dataset

The project uses the **Cardiovascular Disease dataset** containing **70,000 patient records** and 13 original columns.

### Original Features

| Feature | Description |
|---|---|
| `id` | Unique patient identifier |
| `age` | Age originally recorded in days |
| `gender` | Patient gender |
| `height` | Height in centimeters |
| `weight` | Weight in kilograms |
| `ap_hi` | Systolic blood pressure |
| `ap_lo` | Diastolic blood pressure |
| `cholesterol` | Cholesterol level |
| `gluc` | Glucose level |
| `smoke` | Smoking status |
| `alco` | Alcohol consumption |
| `active` | Physical activity |
| `cardio` | Target variable |

### Target Variable

`cardio` / `Cardiovascular_disease`

- `0` / `NO` → No cardiovascular disease
- `1` / `YES` → Cardiovascular disease

---

# 🧹 Data Cleaning

The dataset was checked and cleaned before performing machine learning.

### Cleaning steps performed

- Checked for missing values.
- Checked for duplicate records.
- Removed the `id` column because it is an identifier and does not provide useful predictive information.
- Converted age from days into years.
- Identified invalid and unrealistic blood-pressure values.
- Removed records where:
  - Systolic BP was non-positive.
  - Diastolic BP was non-positive.
  - Systolic BP was less than or equal to diastolic BP.
  - Blood pressure values were outside the selected data-quality limits.
- Checked height and weight for extreme/unrealistic values.
- Removed records outside the selected height and weight data-quality limits.
- Recalculated BMI after cleaning height and weight.

### Blood Pressure Data Quality

The original dataset contained extreme and invalid blood-pressure values, including negative values and unusually large values.

The cleaning rules used were:

```python
df = df[
    (df["systolic_bp"] >= 70) &
    (df["systolic_bp"] <= 250) &
    (df["diastolic_bp"] >= 40) &
    (df["diastolic_bp"] <= 150) &
    (df["systolic_bp"] > df["diastolic_bp"])
].copy()
```

### Height and Weight Data Quality

The selected limits were:

```python
df = df[
    (df["height"] >= 120) &
    (df["height"] <= 200) &
    (df["weight"] >= 30) &
    (df["weight"] <= 200)
].copy()
```

---

# 🔎 Exploratory Data Analysis (EDA)

EDA was performed to understand the distribution of the data and investigate relationships between patient characteristics and cardiovascular disease.

## Target Distribution

The dataset was approximately balanced:

- **No cardiovascular disease:** ~50.52%
- **Cardiovascular disease:** ~49.47%

This means accuracy and recall can both be useful evaluation metrics, while Recall was selected as the primary model-selection metric.

---

## 👥 Gender Analysis

Cardiovascular disease rates were compared across gender groups.

- Gender 1: approximately 49.7% disease rate
- Gender 2: approximately 50.5% disease rate

The difference between the groups was relatively small.

---

## 🧪 Cholesterol Analysis

Cardiovascular disease rate increased across the cholesterol levels:

| Cholesterol Level | Disease Rate |
|---|---:|
| Normal | ~44.0% |
| Above Normal | ~60.2% |
| Well Above Normal | ~76.5% |

This showed a notable relationship between cholesterol level and cardiovascular disease in the dataset.

---

## 🩸 Glucose Analysis

Disease rates across glucose categories were approximately:

| Glucose Level | Disease Rate |
|---|---:|
| Normal | ~48.1% |
| Above Normal | ~59.3% |
| Well Above Normal | ~62.2% |

---

## 🚬 Smoking Analysis

The dataset showed:

- Non-smokers: ~50.2% disease rate
- Smokers: ~47.5% disease rate

---

## 🍺 Alcohol Analysis

The observed disease rates were approximately:

- Non-drinkers: ~50.1%
- Drinkers: ~48.4%

---

## 🏃 Physical Activity Analysis

The observed disease rates were approximately:

- Inactive: ~53.6%
- Active: ~49.1%

---

## 🎂 Age Analysis

Average age:

| Group | Average Age |
|---|---:|
| No cardiovascular disease | ~51.7 years |
| Cardiovascular disease | ~54.9 years |

The cardiovascular-disease group had a higher average age in this dataset.

---

# 📊 Correlation Analysis

Correlation analysis was performed to understand relationships between numerical variables and the target.

Approximate correlations with the target were:

| Feature | Correlation |
|---|---:|
| Age | 0.238 |
| Weight | 0.182 |
| BMI | 0.166 |
| Diastolic BP | 0.066 |
| Systolic BP | 0.054 |
| Height | -0.011 |

These correlations were used as one input when considering feature selection, but feature selection was not based only on correlation.

---

# ⚙️ Feature Engineering

BMI was created using height and weight:

```python
df["BMI"] = df["weight"] / ((df["height"] / 100) ** 2)
```

BMI provides a derived measure of body weight relative to height.

Additional blood-pressure derived features were considered during feature engineering:

```python
df["pulse_pressure"] = (
    df["systolic_bp"] - df["diastolic_bp"]
)

df["MAP"] = (
    df["systolic_bp"] +
    (2 * df["diastolic_bp"])
) / 3
```

For the final selected feature set used in the deployed model, these additional derived blood-pressure features were not included.

---

# 🎯 Feature Selection

Feature selection was performed to reduce unnecessary or redundant variables and create a suitable feature set for the classification models.

The selected features for the final deployed model are:

```python
selected_features = [
    "systolic_bp",
    "cholesterol_level",
    "smoke",
    "alcohol",
    "physical_activity",
    "BMI"
]
```

### Final Model Features

| Feature | Type | Preprocessing |
|---|---|---|
| `systolic_bp` | Numerical | RobustScaler |
| `cholesterol_level` | Categorical/Ordinal | OrdinalEncoder |
| `smoke` | Binary categorical | OneHotEncoder |
| `alcohol` | Binary categorical | OneHotEncoder |
| `physical_activity` | Binary categorical | OneHotEncoder |
| `BMI` | Numerical | RobustScaler |

---

# 🔄 Data Preprocessing

A `ColumnTransformer` was used to apply different preprocessing techniques to different feature types.

### Numerical Features

`RobustScaler` was applied to:

```text
systolic_bp
BMI
```

RobustScaler was selected to reduce the influence of extreme values.

### Ordinal Feature

`OrdinalEncoder` was used for:

```text
cholesterol_level
```

### Binary Categorical Features

`OneHotEncoder` was used for:

```text
smoke
alcohol
physical_activity
```

Unknown categories were handled using:

```python
handle_unknown="ignore"
```

---

# 🧠 Machine Learning Algorithms

The project compares multiple classification algorithms.

The following models were implemented:

1. K-Nearest Neighbors (KNN)
2. Logistic Regression
3. Gaussian Naive Bayes
4. Decision Tree
5. Bagging
6. AdaBoost
7. Gradient Boosting
8. XGBoost
9. Support Vector Machine (SVM)

Hyperparameter tuning was performed using cross-validation, primarily optimizing for **Recall**.

---

# 🔧 Hyperparameter Tuning

`RandomizedSearchCV` and/or `GridSearchCV` were used depending on the model.

The general tuning workflow was:

```text
Training Data
      ↓
Hyperparameter Search
      ↓
Cross Validation
      ↓
Best Parameters
      ↓
Final Model
      ↓
Test Data Evaluation
```

The test dataset was kept separate from hyperparameter tuning to avoid test-data leakage.

---

# 📈 Model Evaluation

Because the project focuses on identifying cardiovascular disease cases, **Recall** was used as the primary model-selection metric.

### Why Recall?

Recall measures the proportion of actual positive cases that the model correctly identifies.

```text
Recall = TP / (TP + FN)
```

A higher Recall means fewer actual cardiovascular disease cases are missed by the model.

Other useful classification metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

---

# 🏆 Model Recall Comparison

The following are the reported **test-set Recall scores** from the model notebooks:

| Model | Test Recall |
|---|---:|
| **AdaBoost** | **70.70%** |
| SVM | 67.17% |
| Decision Tree | 66.80% |
| Gradient Boosting | 66.80% |
| Bagging | 66.72% |
| XGBoost | 66.57% |
| KNN | 65.90% |
| Logistic Regression | 63.06% |
| Gaussian Naive Bayes | 62.31% |

### Selected Model

Based on the test Recall used for this project, **AdaBoost recorded the highest reported Recall of 70.70%**.

The selected AdaBoost configuration was:

```python
AdaBoostClassifier(
    estimator=LogisticRegression(
        C=1,
        max_iter=1000,
        random_state=42
    ),
    n_estimators=100,
    learning_rate=0.2,
    random_state=42
)
```

The reported cross-validation Recall for this configuration was approximately **70.00%**, while the test Recall was approximately **70.70%**.

> Note: The model is selected here specifically according to the project's Recall-based criterion. A complete model comparison can additionally consider Precision, F1-score, ROC-AUC, and other evaluation metrics.

---

# 🚀 Deployment

The selected AdaBoost model was prepared for deployment using a complete Scikit-learn pipeline.

The pipeline contains:

```text
Raw Input
   ↓
ColumnTransformer
   ├── RobustScaler
   ├── OrdinalEncoder
   └── OneHotEncoder
   ↓
AdaBoost
   ↓
Prediction
```

The trained pipeline was saved using Joblib:

```python
joblib.dump(
    model_bundle,
    "cardiovascular_disease_adaboost_pipeline.pkl"
)
```

The saved bundle contains:

- Preprocessing pipeline
- Trained AdaBoost model
- Target LabelEncoder
- Selected feature names

---

# 🖥️ Streamlit Application

A Streamlit application was created to provide an interactive interface for cardiovascular disease prediction.

The application accepts patient information such as:

- Systolic blood pressure
- Diastolic blood pressure
- Height
- Weight
- Cholesterol level
- Smoking status
- Alcohol consumption
- Physical activity

BMI is automatically calculated from height and weight.

The application then sends the required features to the trained pipeline and displays the predicted result.

### Application Structure

```text
Patient Input
     ↓
BMI Calculation
     ↓
Feature DataFrame
     ↓
Saved ML Pipeline
     ↓
AdaBoost Prediction
     ↓
NO / YES Result
```

---

# 📁 Project Structure

```text
Cardiovascular_Disease_Prediction/
│
├── cardio_train.csv
│
├── EDA.ipynb
│
├── Feature Selection and Preprocessing.ipynb
│
├── KNN Algorithm.ipynb
│
├── Logistic Regression.ipynb
│
├── Naive Bayes Algorithm.ipynb
│
├── Decision Tree.ipynb
│
├── Bagging Ensembles.ipynb
│
├── Boosting Ensembles[AdaBoostClassifier].ipynb
│
├── Boosting Ensembles [GradientBoostingClassifier].ipynb
│
├── Boosting Ensembles [XG Boost].ipynb
│
├── Support Vector Machine(SVM).ipynb
│
├── model_recall_scores.csv
│
├── cardiovascular_disease_adaboost_pipeline.pkl
│
├── app.py
│
└── README.md
```

---

# 🛠️ Technologies Used

### Programming Language

- Python

### Data Analysis

- Pandas
- NumPy

### Data Visualization

- Matplotlib
- Seaborn
- Plotly

### Machine Learning

- Scikit-learn
- XGBoost

### Model Persistence

- Joblib

### Deployment

- Streamlit

### Development Environment

- Jupyter Notebook
- Visual Studio Code

---

# 📌 Key Project Findings

- The target variable is approximately balanced between cardiovascular disease and no cardiovascular disease.
- Cholesterol level showed a noticeable relationship with cardiovascular disease in the dataset.
- Higher glucose categories showed higher observed disease rates.
- The cardiovascular-disease group had a higher average age than the non-disease group.
- BMI was created as an engineered feature from height and weight.
- Several classification algorithms were compared using the same primary evaluation criterion.
- AdaBoost produced the highest reported test Recall among the evaluated models.
- The final AdaBoost pipeline was saved for Streamlit deployment.

---

# ⚠️ Disclaimer

This project is developed for **educational and machine learning demonstration purposes**.

The predictions generated by the application should **not be considered a medical diagnosis** and should not replace advice, examination, or diagnosis from a qualified healthcare professional.

---

# 👨‍💻 Author

**Bhargav Naidu**

B.Tech – Computer Science and Engineering

Interested in Data Analytics and Machine Learning.

---

## ⭐ Project Workflow

```text
                DATASET
                   │
                   ▼
             DATA CLEANING
                   │
                   ▼
                 EDA
                   │
                   ▼
          FEATURE ENGINEERING
                   │
                   ▼
           FEATURE SELECTION
                   │
                   ▼
          DATA PREPROCESSING
                   │
                   ▼
       ┌───────────────────────┐
       │  MACHINE LEARNING     │
       │                       │
       │ KNN                   │
       │ Logistic Regression   │
       │ Naive Bayes           │
       │ Decision Tree         │
       │ Bagging               │
       │ AdaBoost              │
       │ Gradient Boosting     │
       │ XGBoost               │
       │ SVM                   │
       └───────────────────────┘
                   │
                   ▼
        HYPERPARAMETER TUNING
                   │
                   ▼
            MODEL EVALUATION
                   │
                   ▼
             ADABOOST MODEL
              Recall 70.70%
                   │
                   ▼
             MODEL SAVING
                   │
                   ▼
              STREAMLIT APP
                   │
                   ▼
              PREDICTION
```
