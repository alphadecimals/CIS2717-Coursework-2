import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold

def loadData():
    # Load the dataset.
    data = pd.read_csv("data/raw/diabetes (1).csv")

    # Display the first 5 rows.
    #print(data.head())

    # Return the dataset.
    return data
    
data = loadData()

def initialAnalysis(data):
    
    # Display the dataset dimensions.
    print("Dataset dimensions:", data.shape)

    # Display the column names.
    print("Column names:", data.columns.tolist())

    # Display the dataset information.
    data.info()

    # Display descriptive statistics.
    print(data.describe())
    
    # Count zero values in each column.
    zero_counts = (data == 0).sum()

    print("Number of zero values per attribute:")
    print(zero_counts)
    
    # Count the number of patients in each outcome category.
    print("\nOutcome distribution:")
    print(data["Outcome"].value_counts())

    # Display percentages.
    print("\nOutcome percentages:")
    print(data["Outcome"].value_counts(normalize=True) * 100)
    
    # Identify any duplicate patient records.
    duplicate_count = data.duplicated().sum()
    print("\nNumber of duplicate records:", duplicate_count)
    
#initialAnalysis(data)

def visualiseCorrelation(data):

    # Calculate correlations between attributes.
    correlation = data.corr()

    # Create the heatmap.
    plt.figure(figsize=(12, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Between Diabetes Dataset Attributes")
    plt.tight_layout()
    plt.show()
    
#visualiseCorrelation(data)

def visualiseDistributions(data):
    # Exclude the target variable.
    features = data.drop(columns=["Outcome"])
    
    #Create histograms for the data features
    features.hist(
        figsize=(14,10),
        bins=20,
        edgecolor="black"
    )
    plt.suptitle("Distribution of Diabetes Dataset Attributes")
    plt.tight_layout()
    plt.show()
    
#visualiseDistributions(data)

def splitData(data):
    # Separate the predictive features and target variable.
    x = data.drop(columns="Outcome")
    y = data["Outcome"]
    # Split the dataset into training and testing sets.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=115,
        random_state=42,
        stratify=y
    )

    return x_train, x_test, y_train, y_test

x_train, x_test, y_train, y_test = splitData(data)

#print("Training features:", X_train.shape)
#print("Testing features:", X_test.shape)
#print("Training labels:", y_train.shape)
#print("Testing labels:", y_test.shape)

def replaceInvalidZeros(data):

    # Create a copy to preserve the original data.
    data = data.copy()

    # Identify attributes where zero represents an invalid measurement.
    invalid_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    # Replace invalid zero values with NaN.
    data[invalid_columns] = data[invalid_columns].replace(0, np.nan)

    return data

x_train = replaceInvalidZeros(x_train)
x_test = replaceInvalidZeros(x_test)

#print("\nMissing training values:")
#print(X_train.isnull().sum())

def createPreprocessor():

    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    return preprocessor

def createDecisionTree():

    model = Pipeline([
        ("preprocessor", createPreprocessor()),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ])

    return model

decision_tree = createDecisionTree()

def createRandomForest():

    model = Pipeline([
        ("preprocessor", createPreprocessor()),
        ("classifier", RandomForestClassifier(random_state=42))
    ])

    return model

random_forest = createRandomForest()

def evaluateModel(model, X_train, y_train):

    # Define the cross-validation strategy.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Define the required evaluation metrics.
    scoring = ["accuracy", "precision", "recall", "f1"]

    # Perform cross-validation.
    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    # Display the mean and standard deviation of each metric.
    for metric in scoring:
        scores = results["test_" + metric]

        print(f"{metric}: {scores.mean():.4f} "
            f"(SD: {scores.std():.4f})")

    return results

print("\nDecision Tree Baseline:")
dt_results = evaluateModel(decision_tree, x_train, y_train)

print("\nRandom Forest Baseline:")
rf_results = evaluateModel(random_forest, x_train, y_train)