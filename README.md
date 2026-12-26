# CIS2717 Coursework 2 – Diabetes Prediction

Github Repository for my CW2 solution.

## Project Overview

This project focuses on the development and evaluation of an Artificial Intelligence (AI) system for predicting diabetes in female patients using machine learning techniques.

The system will utilise two machine learning algorithms to classify patients into one of two categories:

- **1:** Diabetes positive
- **0:** Diabetes negative

## Dataset

The project uses two supplied datasets:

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
- Jupyter Notebook

## Project Status

Initial project environment and directory structure established. Dataset exploration and model development are pending.