
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# Create folders
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("dataset/raw_data/bank-full.csv", sep=";")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Separate features and target
# Duration is excluded to avoid target leakage
X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Select 20% labelled training records
rng = np.random.RandomState(42)

labelled_indices = rng.choice(
    len(X_train),
    size=int(0.20 * len(X_train)),
    replace=False
)

y_semi = np.full(len(X_train), -1)
y_semi[labelled_indices] = y_train.iloc[labelled_indices].to_numpy()

print("\nLabelled training records:", (y_semi != -1).sum())
print("Unlabelled training records:", (y_semi == -1).sum())

# 5. Identify numerical and categorical columns
numerical_columns = X.select_dtypes(include="number").columns
categorical_columns = X.select_dtypes(include="str").columns

# 6. Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numerical_columns),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_columns)
])

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nData preprocessing completed!")

# 7. Create semi-supervised model
base_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

semi_model = SelfTrainingClassifier(
    estimator=base_model,
    threshold=0.80,
    max_iter=10
)

# 8. Train model
semi_model.fit(X_train_processed, y_semi)

print("\nSemi-Supervised model trained successfully!")

# 9. Predict test data
predictions = semi_model.predict(X_test_processed)
probabilities = semi_model.predict_proba(X_test_processed)[:, 1]

# 10. Evaluate model
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

print("\nMODEL PERFORMANCE")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["No", "Yes"],
    zero_division=0
))

# Count records that received pseudo-labels
pseudo_labelled_count = np.sum(semi_model.labeled_iter_ > 0)

print("\nPseudo-labelled records:", pseudo_labelled_count)

# 11. Graph 1: Labelled vs Unlabelled data
plt.figure(figsize=(7, 5))

plt.bar(
    ["Labelled", "Unlabelled"],
    [(y_semi != -1).sum(), (y_semi == -1).sum()]
)

plt.title("Labelled vs Unlabelled Training Data")
plt.xlabel("Data Type")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("results/semi_supervised_data_distribution.png")
plt.show()
plt.close()

# 12. Graph 2: Confusion Matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No", "Yes"],
    yticklabels=["No", "Yes"]
)

plt.title("Semi-Supervised Learning - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("results/semi_supervised_confusion_matrix.png")
plt.show()
plt.close()

# 13. Graph 3: Performance Metrics
metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}

plt.figure(figsize=(8, 5))

plt.bar(metrics.keys(), metrics.values())

plt.title("Semi-Supervised Learning - Performance")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("results/semi_supervised_performance.png")
plt.show()
plt.close()

# 14. Graph 4: ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, probabilities)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.title("Semi-Supervised Learning - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("results/semi_supervised_roc_curve.png")
plt.show()
plt.close()

# 15. Save trained model and preprocessing
joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": semi_model
    },
    "models/semi_supervised_model.pkl"
)

# Save performance metrics
pd.DataFrame([metrics]).to_csv(
    "results/semi_supervised_metrics.csv",
    index=False
)

print("\n========================================")
print("SEMI-SUPERVISED LEARNING COMPLETED!")
print("========================================")
print("Four graphs saved in results folder.")
print("Trained model saved in models folder.")
print("Performance metrics saved successfully.")

