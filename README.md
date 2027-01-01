# CIS2717 Coursework 2 – Diabetes Prediction

Github Repository for my CW2 solution.

## Project Overview

This project focuses on the development and evaluation of an Artificial Intelligence (AI) system for predicting diabetes in female patients using machine learning techniques.

The system will utilise two machine learning algorithms to classify patients into one of two categories:

- **1:** Diabetes positive
- **0:** Diabetes negative

## Dataset

The project uses a dataset that was divided using a stratified training and testing split with a random state of 42:

| Dataset | Instances | Attributes |
|---|---:|---:|
| Training | 653 | 8 |
| Testing | 115 | 8 |

The training dataset contains the ground-truth outcome labels.

## Machine Learning Methods

The following algorithms are proposed for investigation:

1. Decision Tree
2. Random Forest

Both algorithms will be evaluated and their performance compared.

## Evaluation Metrics

The models will be assessed using:

- Accuracy
- Precision
- Recall
- F1-score

Hyperparameter tuning will also be conducted to investigate the impact of different parameter configurations.

## Project Structure

```text
CIS2717-CW2/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   └── main.py
├── models/
│   ├── decision_tree.joblib
│   └── random_forest.joblib
├── results/
├── figures/
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Installation

Install the required dependencies from the project root directory:

```text
python -m pip install -r requirements.txt
```

## Running the Application

Execute the following command from the project root directory:

```text
python src/main.py
```

The initial menu provides three options:

1. Train and evaluate models.
2. Use saved models
3. Exit.

Training may take several minutes due to hyperparameter optimisation. Any displayed graph windows must be closed for execution to continue.

## Console Application

The prediction system provides the following functionality:

1. Predict using Decision Tree.
2. Predict using Random Forest.
3. Compare both model predictions.
4. Display model performance.
5. Exit.

Input validation and missing-value handling are implemented to improve system reliability.

Previously trained models are stored using Joblib, allowing predictions to be generated without repeated training.

## Project Status

Code implementation completed. Report pending.