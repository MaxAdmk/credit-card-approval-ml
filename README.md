# 💳 Credit Card Approval Prediction

A machine learning project for predicting credit card approval risk based on client demographic and credit history data.

---

## 📌 Overview

This project builds an end-to-end machine learning pipeline to classify whether a credit card applicant is likely to default.

The solution includes:

* Data preprocessing and feature engineering
* Handling imbalanced data using SMOTE
* Training a classification model using Random Forest
* Model evaluation with multiple metrics
* Visualization of performance (confusion matrix, feature importance)
* Inference pipeline for real-world predictions

---

## 📊 Dataset

The dataset is sourced from Kaggle:

* `application_record.csv` — client demographic and financial data
* `credit_record.csv` — historical credit behavior

### Target Definition

A client is labeled as:

* **1 (Risk / Default)** → if any overdue status (1–5) appears
* **0 (Good Client)** → otherwise

---

## ⚙️ Machine Learning Pipeline

### 1. Data Processing

* Merging application and credit datasets
* Handling missing values (median imputation)
* Removing non-informative features (e.g., ID)

### 2. Feature Engineering

* Converting time-based features:

  * `DAYS_BIRTH` → `AGE`
  * `DAYS_EMPLOYED` → `EMPLOYED_YEARS`
* Removing redundant columns

### 3. Encoding

* Categorical features encoded using Label Encoding
* Encoders are persisted for consistent inference

### 4. Handling Class Imbalance

* Applied **SMOTE (Synthetic Minority Over-sampling Technique)**
* Balanced training dataset to improve recall

### 5. Model Training

* Model: Random Forest
* Trained on balanced dataset
* Robust to noise and nonlinear relationships

---

## 📈 Model Evaluation

The model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### ⚠️ Important Note

Due to class imbalance, **accuracy is not the primary metric**.

Focus is placed on:

* **Recall** → detecting risky clients
* **F1-score** → balance between precision and recall

---

## 📊 Visualizations

The project includes:

### 🔹 Confusion Matrix

* Absolute values
* Normalized percentages
* Highlights model errors (FP / FN)

### 🔹 Feature Importance

* Top 15 most influential features
* Helps interpret model decisions

---

## 🤖 Inference Pipeline

A production-like prediction function is implemented:

```python
predict_client(raw_data: dict) -> dict
```

### Features:

* Applies same preprocessing as training
* Handles unseen categorical values
* Outputs:

  * Decision (`APPROVED` / `DECLINED`)
  * Risk probability
  * Predicted label

---

## 🧪 Example Predictions

Two sample clients are evaluated:

* High-risk profile → likely declined
* Low-risk profile → likely approved

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
```

### 2. Run the script

```bash
python credit_approval.py
```

---

## 📂 Project Structure

```bash
.
├── data/
│   ├── application_record.csv
│   └── credit_record.csv
├── credit_approval.py
├── confusion_matrix.png
├── feature_importance.png
└── README.md
```

---

## 🧠 Key Insights

* Class imbalance significantly affects model performance
* SMOTE improves detection of risky clients
* Recall is critical in financial risk modeling
* Feature importance reveals key decision drivers

---

## ⚠️ Limitations

* Model performance is limited by dataset imbalance
* Label encoding may introduce ordinal bias
* No hyperparameter tuning (GridSearch) applied in final version
* No cross-validation

---

## 👨‍💻 Author

MaxAdmk

---

## 📜 License

This project is for educational purposes.
