import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

#I would import SciKitLearn as a whole but last time I tried it refused to work unless I pulled each individual part I needed out.
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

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

#print("\nDecision Tree Baseline:")
#dt_results = evaluateModel(decision_tree, x_train, y_train)

#print("\nRandom Forest Baseline:")
#rf_results = evaluateModel(random_forest, x_train, y_train)

def tuneModel(model, parameters, x_train, y_train):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=parameters,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1"],
        refit="f1",
        n_jobs=1,
        return_train_score=True
    )

    grid_search.fit(x_train, y_train)

    print("Best parameters:", grid_search.best_params_)
    print("Best F1-score:", grid_search.best_score_)
    
    # Identify the best parameter configuration.
    best_index = grid_search.best_index_

    # Display the evaluation metrics for the best configuration.
    for metric in ["accuracy", "precision", "recall", "f1"]:

        mean_score = grid_search.cv_results_[
            "mean_test_" + metric
        ][best_index]

        std_score = grid_search.cv_results_[
            "std_test_" + metric
        ][best_index]

        print(f"{metric}: {mean_score:.4f} "
            f"(SD: {std_score:.4f})")

    return grid_search

dt_parameters = {
    "classifier__criterion": ["gini", "entropy"],
    "classifier__max_depth": [3, 5, 10, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__class_weight": [None, "balanced"]
}

rf_parameters = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__class_weight": [None, "balanced"]
}
'''
print("\nDecision Tree Hyperparameter Tuning:")'''
dt_tuned = tuneModel(
    decision_tree, dt_parameters, x_train, y_train
)
'''

print("\nRandom Forest Hyperparameter Tuning:")'''
rf_tuned = tuneModel(
    random_forest, rf_parameters, x_train, y_train
)
'''

def saveTuningResults(grid_search, filename):

    # Create the results directory if it does not exist.
    os.makedirs("results", exist_ok=True)

    # Convert experimental results into a DataFrame.
    results = pd.DataFrame(grid_search.cv_results_)

    # Sort configurations by validation F1-score.
    results = results.sort_values("rank_test_f1")

    # Export the experimental results.
    results.to_csv(
        f"results/{filename}",
        index=False
    )
    
saveTuningResults(dt_tuned, "decision_tree_tuning.csv")
saveTuningResults(rf_tuned, "random_forest_tuning.csv")
'''
def evaluateTestModel(model, x_test, y_test):

    # Generate predictions.
    y_pred = model.predict(x_test)

    # Calculate evaluation metrics.
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred)
    }

    # Display evaluation metrics.
    for metric, score in metrics.items():
        print(f"{metric}: {score:.4f}")

    # Display the confusion matrix.
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return metrics, y_pred

print("\nDecision Tree Test Results:")
dt_test_metrics, dt_predictions = evaluateTestModel(
    dt_tuned.best_estimator_, x_test, y_test
)

print("\nRandom Forest Test Results:")
rf_test_metrics, rf_predictions = evaluateTestModel(
    rf_tuned.best_estimator_, x_test, y_test
)

# Train the baseline models using default hyperparameters.
decision_tree.fit(x_train, y_train)
random_forest.fit(x_train, y_train)

print("\nDecision Tree Baseline Test Results:")
dt_baseline_metrics, dt_baseline_predictions = evaluateTestModel(
    decision_tree, x_test, y_test
)

print("\nRandom Forest Baseline Test Results:")
rf_baseline_metrics, rf_baseline_predictions = evaluateTestModel(
    random_forest, x_test, y_test
)

def visualiseModelPerformance(results):

    # Convert the model results into a DataFrame.
    results_df = pd.DataFrame(results).T

    # Convert scores into percentages.
    results_df = results_df * 100

    # Create a grouped bar chart.
    ax = results_df.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    plt.title("Baseline and Tuned Model Performance")
    plt.ylabel("Score (%)")
    plt.xlabel("Machine Learning Model")
    plt.ylim(0, 100)
    plt.xticks(rotation=15)
    plt.legend(loc="upper center", ncol=4)

    # Display numerical values above the bars.
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f",
            fontsize=8
        )

    plt.tight_layout()

    # Save the figure for the report.
    os.makedirs("results", exist_ok=True)
    plt.savefig(
        "results/model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    
'''visualiseModelPerformance({
    "Decision Tree Baseline": dt_baseline_metrics,
    "Decision Tree Tuned": dt_test_metrics,
    "Random Forest Baseline": rf_baseline_metrics,
    "Random Forest Tuned": rf_test_metrics
})'''

def visualiseFeatureImportance(model, model_name):

    # Extract the trained classifier from the pipeline.
    classifier = model.named_steps["classifier"]

    # Obtain feature importance scores.
    importance = pd.Series(
        classifier.feature_importances_,
        index=x_train.columns
    ).sort_values(ascending=True)

    # Create a horizontal bar chart.
    plt.figure(figsize=(10, 6))

    importance.plot(kind="barh", color="steelblue")

    plt.title(f"{model_name} Feature Importance")
    plt.xlabel("Feature Importance Score")
    plt.ylabel("Patient Attribute")
    plt.tight_layout()

    plt.savefig(
        f"results/{model_name.lower().replace(' ', '_')}_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print(importance.sort_values(ascending=False))
    
'''
visualiseFeatureImportance(
    dt_tuned.best_estimator_,
    "Decision Tree"
)

visualiseFeatureImportance(
    rf_tuned.best_estimator_,
    "Random Forest"
)
'''

def analyseOverfitting(grid_search, model_name):

    best_index = grid_search.best_index_

    print(f"\n{model_name} Overfitting Analysis:")

    for metric in ["accuracy", "precision", "recall", "f1"]:

        train_score = grid_search.cv_results_[
            "mean_train_" + metric
        ][best_index]

        validation_score = grid_search.cv_results_[
            "mean_test_" + metric
        ][best_index]

        gap = train_score - validation_score

        print(f"\n{metric}:")
        print(f"Training: {train_score:.4f}")
        print(f"Validation: {validation_score:.4f}")
        print(f"Gap: {gap:.4f}")
        
#analyseOverfitting(dt_tuned, "Decision Tree")
#analyseOverfitting(rf_tuned, "Random Forest")

def visualiseConfusionMatrix(y_test, y_pred, model_name):

    matrix = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Outcome")
    plt.ylabel("Actual Outcome")
    plt.tight_layout()

    plt.savefig(
        f"results/{model_name.lower().replace(' ', '_')}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    
visualiseConfusionMatrix(
    y_test, dt_predictions, "Decision Tree"
)

visualiseConfusionMatrix(
    y_test, rf_predictions, "Random Forest"
)

def saveModel(model, filename):

    # Create the model storage directory.
    os.makedirs("models", exist_ok=True)

    # Save the trained model.
    joblib.dump(model, f"models/{filename}")

    print(f"Model saved: {filename}")
    
saveModel(
    dt_tuned.best_estimator_,
    "decision_tree.joblib"
)

saveModel(
    rf_tuned.best_estimator_,
    "random_forest.joblib"
)