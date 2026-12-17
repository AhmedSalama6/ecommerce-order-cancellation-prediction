# E-Commerce Order Cancellation Prediction

A team capstone project using the **Olist Brazilian E-Commerce** dataset to explore order behavior and build a machine-learning model for identifying canceled orders.

> **Target definition:** In the supplied notebook, the binary target is created as `1` when `order_status == 'canceled'` and `0` otherwise. Therefore, this implementation predicts **order cancellations**

## Project overview

The project brings together data loading, data auditing, preprocessing, exploratory data analysis (EDA), feature engineering, model comparison, hyperparameter tuning, evaluation, and model export.

The dataset is publicly available on Kaggle:

- [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The dataset is not included in this repository. Download the dataset from Kaggle and place the required CSV files in the location expected by the notebook before running it.

## My contribution: Machine Learning

My primary contribution to the team project was the machine-learning workflow. This included:

- Preparing model inputs and defining the prediction target.
- Applying categorical encoding and numerical preprocessing.
- Using a stratified train/test split to preserve the minority-class proportion.
- Establishing a majority-class `DummyClassifier` baseline.
- Comparing Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors.
- Evaluating models with stratified 5-fold cross-validation.
- Exploring class weighting to address severe class imbalance.
- Tuning the Random Forest classifier with `GridSearchCV`.
- Evaluating the selected model using precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- Reviewing feature importance and exporting the trained estimator with Joblib.

The notebook also contains the wider team workflow, including data preparation and EDA. The section above describes my main area of responsibility rather than claiming sole ownership of every project stage.

## Machine-learning workflow

1. **Target creation** — `returned` is set to 1 for canceled orders and 0 for other statuses.
2. **Feature selection** — identifiers, target-derived status, review fields, and several timestamp columns are removed from the model input.
3. **Preprocessing** — categorical columns are label-encoded; numerical missing values are filled using medians. A `StandardScaler` is fitted in the notebook
4. **Data splitting** — an 80/20 train/test split is performed with stratification and `random_state=42`.
5. **Baseline and model comparison** — a most-frequent dummy baseline is compared with Logistic Regression, Decision Tree, Random Forest, and KNN.
6. **Cross-validation and class weighting** — stratified 5-fold cross-validation is used to compare model metrics, including experiments with class weighting.
7. **Hyperparameter tuning** — Random Forest is tuned with `GridSearchCV`, using macro F1 as the search metric.
8. **Final evaluation and export** — the selected estimator is evaluated on the holdout set, feature importance is inspected, and the model is exported with Joblib.

## Reported results

The following values are taken from the saved notebook outputs for the final holdout evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 99.40% |
| Precision (positive class) | 100.00% |
| Recall (positive class) | 6.12% |
| Macro F1-score | 55.62% |
| ROC-AUC (using predicted probabilities) | 96.58% |

The positive class is extremely rare. The notebook's cleaned modeling data reports approximately **0.64%** positive examples. The holdout classification report contains 49 positive examples, of which the final model detects 3.


## Repository structure

```text
ecommerce-order-cancellation-prediction/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── Capstone_Model_Analysis.ipynb
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/<your-github-username>/ecommerce-order-cancellation-prediction.git
cd ecommerce-order-cancellation-prediction
```

### 2. Install dependencies

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download the Olist dataset from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Extract the CSV files and make them available at the paths referenced by the notebook.

### 4. Run the notebook

Open `notebooks/Capstone_Model_Analysis.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run the cells in order.

## Tools and technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib, Seaborn, and Plotly
- Joblib
- Jupyter Notebook

