"""
Task 2: Predictive Modeling Using Machine Learning
Goal: Build models to predict outcomes from given data (supervised learning).

Dataset : Breast Cancer Wisconsin (built into scikit-learn, no download needed)
Target  : 0 = malignant, 1 = benign
Models  : Logistic Regression, Decision Tree, Random Forest
Metrics : Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
"""

from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if running in Jupyter / Colab
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc,
                             classification_report)

# ------------------------------------------------------------------
# 1. Load and explore data
# ------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

data = load_breast_cancer(as_frame=True)
df = data.frame
X, y = data.data, data.target

print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Class distribution:\n", y.value_counts().rename({0: "malignant", 1: "benign"}))

# ------------------------------------------------------------------
# 2. Train / test split (80/20, stratified)
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

# ------------------------------------------------------------------
# 3. Define models
# ------------------------------------------------------------------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

# ------------------------------------------------------------------
# 4. Train, test and evaluate
# ------------------------------------------------------------------
results, fitted, probs = [], {}, {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    cv = cross_val_score(model, X, y, cv=5, scoring="accuracy").mean()
    fpr, tpr, _ = roc_curve(y_test, prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1-Score": f1_score(y_test, pred),
        "ROC-AUC": auc(fpr, tpr),
        "5-Fold CV Acc": cv,
    })
    fitted[name], probs[name] = pred, (fpr, tpr)

    print(f"\n===== {name} =====")
    print(classification_report(y_test, pred, target_names=["malignant", "benign"]))

results_df = pd.DataFrame(results).set_index("Model").round(4)
print("\nMODEL COMPARISON\n", results_df)
results_df.to_csv(OUTPUT_DIR / "model_comparison.csv")

# ------------------------------------------------------------------
# 5. Visualisations
# ------------------------------------------------------------------
# 5a. Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, pred) in zip(axes, fitted.items()):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Malignant", "Benign"],
                yticklabels=["Malignant", "Benign"])
    ax.set_title(f"{name}\nAccuracy: {accuracy_score(y_test, pred):.3f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
plt.close()

# 5b. ROC curves
plt.figure(figsize=(7, 6))
for name, (fpr, tpr) in probs.items():
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150)
plt.close()

# 5c. Accuracy comparison bar chart
results_df["Accuracy"].plot(kind="bar", figsize=(7, 5), color=["#2563eb", "#10b981", "#f59e0b"])
plt.ylim(0.85, 1.0)
plt.ylabel("Test Accuracy")
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accuracy_comparison.png", dpi=150)
plt.close()

# 5d. Random Forest feature importance (top 10)
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)
imp.sort_values().plot(kind="barh", figsize=(8, 5), color="#2563eb")
plt.title("Random Forest - Top 10 Important Features")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# 6. Conclusion
# ------------------------------------------------------------------
best = results_df["Accuracy"].idxmax()
print(f"\nBest model by test accuracy: {best} "
      f"({results_df.loc[best, 'Accuracy']:.2%})")
print(f"Charts saved to {OUTPUT_DIR}: confusion_matrices.png, roc_curves.png, "
      "accuracy_comparison.png, feature_importance.png")
