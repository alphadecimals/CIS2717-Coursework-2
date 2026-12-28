import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def loadData():
    # Load the ddataset.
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
    
initialAnalysis(data)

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
    
visualiseCorrelation(data)