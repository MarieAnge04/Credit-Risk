# Credit Risk & Loan Default Prediction

A machine learning project that predicts the likelihood of loan default using borrower financial and credit-related features.

The project compares multiple classification models, evaluates their predictive performance, and uses SHAP to explain which features contribute most strongly to individual predictions.

## Project Overview

The dataset contains more than **30,000 borrower records**.

The goal of the project is to identify patterns associated with loan default and build a model that can estimate borrower risk based on financial and credit-history information.

The project includes:

* Data preprocessing
* Feature engineering
* Machine learning model training
* Model comparison
* Performance evaluation
* Model explainability using SHAP

## Features

The models use engineered borrower features related to:

* Debt
* Credit utilization
* Delinquency history

These features are used to help distinguish lower-risk borrowers from borrowers who may be more likely to default.

## Models

Three classification models were compared:

* Logistic Regression
* Random Forest
* XGBoost

The models were evaluated using:

* ROC-AUC
* Precision
* Recall
* Cross-validation

## Results

XGBoost produced the strongest performance, achieving a **0.86 ROC-AUC**.

SHAP was then used to examine the factors influencing individual predictions and provide greater transparency into the model's risk assessments.

## Tech Stack

* Python
* Pandas
* scikit-learn
* XGBoost
* SHAP

## Project Workflow

1. Load and preprocess borrower data
2. Engineer financial and credit-risk features
3. Split the data into training and testing sets
4. Train Logistic Regression, Random Forest, and XGBoost models
5. Compare model performance using classification metrics
6. Select the strongest-performing model
7. Use SHAP to interpret model predictions

## Installation

Clone the repository:

```bash
git clone https://github.com/MarieAnge04/Credit-Risk.git
cd Credit-Risk
```

Install the required Python libraries:

```bash
pip install pandas scikit-learn xgboost shap
```

Then run the main project file or notebook included in the repository.

## Model Explainability

Predictive performance is only one part of credit-risk modeling. It is also important to understand why a model makes a particular prediction.

This project uses **SHAP** to identify the features that contribute most strongly to individual borrower risk predictions.

This allows the model's output to be interpreted rather than treated as a black-box prediction.

## Purpose

This project explores how machine learning can be applied to financial risk analysis.

It demonstrates the process of turning borrower information into predictive features, comparing multiple classification approaches, evaluating their performance, and interpreting the final model's decisions.

## Future Improvements

Possible future improvements include:

* Testing additional machine learning models
* Expanding the feature set
* Improving hyperparameter tuning
* Building an interactive risk-prediction interface
* Adding visual dashboards for model performance
* Comparing model fairness across borrower groups
* Deploying the model through an API

## Disclaimer

This project is intended for educational and experimental purposes. The predictions should not be used to make real-world lending or financial decisions without additional validation, regulatory review, and appropriate risk controls.
