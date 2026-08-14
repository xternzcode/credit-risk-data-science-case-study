Credit Risk Data Science Case Study

Overview
This repository contains the machine-learning analysis developed for Individual Task 1: Part 1 at RMIT University.

The case study investigates how data science and machine-learning models can support credit-risk assessment and lending decisions. The analysis was designed in relation to the Data Science Manager (Credit Risk & Growth) role at NOW Finance.

Two consumer credit-risk datasets were analysed separately using:
- Logistic Regression
- Random Forest

The workflow includes data preparation, preprocessing, cross-validation, hyperparameter tuning, model evaluation, threshold optimisation and permutation feature-importance analysis.

Business Context
Credit-risk models can help lenders estimate the likelihood that an applicant or customer may represent higher financial risk.

In lending, classification errors can have different consequences:
- A false negative may classify a risky borrower as low risk.
- A false positive may incorrectly flag a reliable borrower as risky.

For the German Credit dataset, the supplied cost matrix makes misclassifying a bad-credit applicant as good five times more costly than the opposite error. Therefore, cost-sensitive threshold optimisation was also performed.

Datasets

1. Statlog German Credit Data
Source:
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

The dataset contains:
- 1,000 observations
- 20 predictor variables
- Numerical and categorical applicant characteristics
- Target classes representing good and bad credit risk

For modelling:
- Good credit was encoded as 0
- Bad credit was encoded as 1

2. Default of Credit Card Clients
Source:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

The dataset contains:
- 30,000 observations
- 23 predictor variables after removing the ID field
- Credit limits
- Repayment history
- Bill amounts
- Previous payments
- Demographic variables
- Next-month default target

The datasets were analysed separately because their populations, time periods and target definitions are different.

Data Preparation

German Credit
- Assigned the supplied feature names
- Separated numerical and categorical variables
- Converted the target: 1 = Good to 0; 2 = Bad to 1
- Checked missing values and duplicates
- Applied one-hot encoding to categorical variables
- Standardised numerical variables for Logistic Regression

Taiwan Credit
- Loaded the second row as the header
- Removed the ID field
- Grouped EDUCATION values 0, 5 and 6 into category 4
- Grouped MARRIAGE = 0 into category 3
- Checked missing values and duplicates
- One-hot encoded categorical variables
- Standardised numerical variables for Logistic Regression

Modelling Approach
Each dataset used:
- 80/20 stratified train-test split
- Random state of 42
- Five-fold stratified cross-validation

The held-out test sets were not used during hyperparameter or threshold selection.

Logistic Regression
- Standardisation of numerical variables
- One-hot encoding of categorical variables
- Cross-validation to tune the regularisation parameter

Random Forest
- One-hot encoded categorical variables
- Hyperparameter tuning for tree depth and minimum leaf size
- Class-aware training settings where appropriate

Hyperparameters were selected using ROC-AUC.

Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC
- Confusion Matrix

Standard Test Results
Dataset | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC
German | Logistic Regression | 0.785 | 0.698 | 0.500 | 0.583 | 0.808 | 0.646
German | Random Forest | 0.765 | 0.651 | 0.467 | 0.544 | 0.800 | 0.642
Taiwan | Logistic Regression | 0.813 | 0.657 | 0.327 | 0.437 | 0.759 | 0.527
Taiwan | Random Forest | 0.816 | 0.661 | 0.342 | 0.451 | 0.775 | 0.555

Threshold Optimisation

German Credit
Logistic Regression:
- Selected threshold: 0.186
- Recall: 0.883
- F1: 0.573
- Weighted cost: 107

Random Forest:
- Selected threshold: 0.217
- Recall: 0.917
- F1: 0.570
- Weighted cost: 103

Taiwan Credit
Logistic Regression:
- Selected threshold: 0.264
- Recall: 0.506
- F1: 0.519

Random Forest:
- Selected threshold: 0.305
- Recall: 0.528
- F1: 0.539

Model Generalisation
Absolute ROC-AUC gaps:
German | Logistic Regression | 0.025
German | Random Forest | 0.001
Taiwan | Logistic Regression | 0.010
Taiwan | Random Forest | 0.008

Feature Importance

German Credit
1. Checking-account status
2. Credit history
3. Credit amount

Taiwan Credit
1. PAY_0 - most recent repayment status
2. PAY_2 - earlier repayment status
3. LIMIT_BAL - credit limit

These are predictive associations rather than causal relationships.

Key Findings
- Logistic Regression slightly outperformed Random Forest on German Credit using standard ROC-AUC.
- Random Forest produced the lower German cost-sensitive classification cost after threshold optimisation.
- Random Forest performed better overall on the Taiwan dataset.
- Standard 0.50 thresholds produced relatively low recall for higher-risk/default customers.
- Threshold optimisation substantially improved minority-class detection.
- Repayment behaviour was particularly important in the Taiwan dataset.
- Applicant credit and account characteristics were important in German Credit.

Limitations
- German Credit contains only 1,000 observations.
- Both datasets are historical.
- Both datasets originate outside Australia.
- Their customer populations differ from current Australian consumer-lending populations.
- The target definitions differ between the two datasets.
- Some demographic variables may introduce fairness concerns.
- Predictive importance should not be interpreted as causality.

Repository Structure
credit-risk-data-science-case-study/
|-- README.md
|-- requirements.txt
|-- credit_risk_analysis.ipynb
|-- german_credit.data
|-- default_credit_card_clients.csv
`-- outputs/
    |-- standard_model_results.csv
    |-- cv_vs_test_auc.csv
    |-- german_cost_sensitive_results.csv
    |-- taiwan_threshold_results.csv
    |-- german_feature_importance.csv
    `-- taiwan_feature_importance.csv

Running the Analysis
1. Open credit_risk_analysis.ipynb in Google Colab.
2. Run the notebook cells in order.
3. Upload german_credit.data and default_credit_card_clients.csv when prompted.
4. The notebook will perform preprocessing, model training, evaluation, threshold analysis and feature-importance analysis.
5. Output CSV files will be generated.

Requirements
numpy
pandas
matplotlib
scikit-learn

Reproducibility
RANDOM_STATE = 42

The test datasets are kept separate from model development, and threshold optimisation uses out-of-fold training predictions to reduce the risk of test-set leakage.

Author
Soham Rasam
Master of Data Science
RMIT University
Student ID: s4176152

Academic Use
This repository was created as part of an RMIT University data science case study. Generative AI assistance used during the assignment is disclosed in the submitted report and accompanying AI declaration.
