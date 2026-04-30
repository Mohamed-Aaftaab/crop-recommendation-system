"""
crop_recommendation.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Enhancing Farming Efficiency Using KNN and SVM Algorithms
Final Year Project — B.E. Computer Science (AI Specialization)

Author  : Mohamed Aaftaab A (Reg. No. 41731075)
Guide   : Dr. S. Nivetha, M.E., Ph.D.
Institute: Sathyabama Institute of Science and Technology, Chennai
Period  : June 2024 – August 2024

Description:
    Trains K-Nearest Neighbour (KNN) and Support Vector Machine (SVM)
    classifiers on 2200 real agricultural records to recommend the most
    suitable crop based on soil nutrients and environmental conditions.
    Produces per-label accuracy plots, precision/F1 charts, and
    side-by-side confusion matrices for model comparison.

Usage:
    python crop_recommendation.py

Dataset columns:
    N           — Nitrogen content in soil (kg/ha)
    P           — Phosphorus content in soil (kg/ha)
    K           — Potassium content in soil (kg/ha)
    temperature — Ambient temperature (°C)
    humidity    — Relative humidity (%)
    ph          — Soil pH value
    rainfall    — Annual rainfall (mm)
    label       — Recommended crop (target)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ─── Configuration ────────────────────────────────────────────
DATA_PATH    = "Crop_recommendation.csv"
FEATURES     = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET       = "label"
TEST_SIZE    = 0.2
RANDOM_STATE = 42
KNN_K        = 5
SVM_KERNEL   = "linear"

# ─── 1. Load Data ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  Crop Recommendation — KNN vs SVM")
print("=" * 55)

data = pd.read_csv(DATA_PATH)
print(f"\n✅ Dataset : {len(data)} records | {data[TARGET].nunique()} crops")
print(f"   Features : {FEATURES}\n")

X = data[FEATURES]
y = data[TARGET]

# ─── 2. Train / Test Split & Scaling ─────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─── 3. Train Models ──────────────────────────────────────────
print("⏳ Training KNN (k=5) ...")
knn      = KNeighborsClassifier(n_neighbors=KNN_K)
knn.fit(X_train_s, y_train)
knn_pred = knn.predict(X_test_s)

print("⏳ Training SVM (linear kernel) ...")
svm      = SVC(kernel=SVM_KERNEL, random_state=RANDOM_STATE)
svm.fit(X_train_s, y_train)
svm_pred = svm.predict(X_test_s)

# ─── 4. Accuracy Summary ─────────────────────────────────────
knn_acc = accuracy_score(y_test, knn_pred) * 100
svm_acc = accuracy_score(y_test, svm_pred) * 100

print(f"\n{'─'*40}")
print(f"  KNN Accuracy : {knn_acc:.2f}%")
print(f"  SVM Accuracy : {svm_acc:.2f}%")
print(f"  Winner       : {'SVM ✅' if svm_acc >= knn_acc else 'KNN ✅'}")
print(f"{'─'*40}\n")

# ─── 5. Per-Label Metrics ─────────────────────────────────────
knn_report = classification_report(y_test, knn_pred, output_dict=True)
svm_report = classification_report(y_test, svm_pred, output_dict=True)

selected_labels = sorted(data[TARGET].unique())
metrics         = ["precision", "f1-score"]

knn_values = {m: [knn_report[l][m] * 100 for l in selected_labels] for m in metrics}
svm_values = {m: [svm_report[l][m] * 100 for l in selected_labels] for m in metrics}

# Per-label accuracy from confusion matrix
knn_cm      = confusion_matrix(y_test, knn_pred, labels=selected_labels)
svm_cm      = confusion_matrix(y_test, svm_pred, labels=selected_labels)

knn_acc_per = [(knn_cm[i, i] / knn_cm[i].sum()) * 100 for i in range(len(selected_labels))]
svm_acc_per = [(svm_cm[i, i] / svm_cm[i].sum()) * 100 for i in range(len(selected_labels))]

# ─── 6. Plots ────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {"knn": "#2563EB", "svm": "#16A34A"}

def line_chart(labels, knn_vals, svm_vals, title, ylabel, filename):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
    for ax, vals, model, color in zip(
        axes,
        [knn_vals, svm_vals],
        ["KNN", "SVM"],
        [COLORS["knn"], COLORS["svm"]],
    ):
        ax.plot(labels, vals, marker="o", linestyle="-", color=color,
                linewidth=2, markersize=6, label=model)
        ax.set_title(f"{model} — {title}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Crop Label", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(70, 102)
        ax.tick_params(axis="x", rotation=90)
        ax.legend()
        ax.grid(True, alpha=0.4)
    plt.suptitle(f"KNN vs SVM — {title}", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"outputs/{filename}.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"   Saved → outputs/{filename}.png")

import os; os.makedirs("outputs", exist_ok=True)

# Plot 1 — Per-label accuracy
line_chart(selected_labels, knn_acc_per, svm_acc_per,
           "Per-Label Accuracy", "Accuracy (%)", "01_per_label_accuracy")

# Plot 2 & 3 — Precision and F1
for metric in metrics:
    line_chart(selected_labels, knn_values[metric], svm_values[metric],
               metric.capitalize(), "Score (%)",
               f"0{'2' if metric == 'precision' else '3'}_{metric}")

# Plot 4 — Side-by-side confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, cm, pred, model, cmap in zip(
    axes,
    [knn_cm, svm_cm],
    [knn_pred, svm_pred],
    ["KNN", "SVM"],
    ["Blues", "Greens"],
):
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap,
        xticklabels=selected_labels, yticklabels=selected_labels,
        ax=ax, linewidths=0.5
    )
    acc = accuracy_score(y_test, pred) * 100
    ax.set_title(f"{model} Confusion Matrix  (Acc: {acc:.2f}%)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("Actual Label", fontsize=10)
    ax.tick_params(axis="x", rotation=90)
    ax.tick_params(axis="y", rotation=0)

plt.tight_layout()
plt.savefig("outputs/04_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("   Saved → outputs/04_confusion_matrices.png")

# ─── 7. Predict Function ──────────────────────────────────────
def predict_crop(N, P, K, temperature, humidity, ph, rainfall, model="svm"):
    """
    Predict the best crop for given soil and environment values.

    Args:
        N, P, K       : Soil nutrient levels (kg/ha)
        temperature   : Temperature in °C
        humidity      : Relative humidity (%)
        ph            : Soil pH
        rainfall      : Annual rainfall (mm)
        model         : 'svm' (default, higher accuracy) or 'knn'

    Returns:
        Recommended crop name (str)
    """
    input_data = scaler.transform([[N, P, K, temperature, humidity, ph, rainfall]])
    clf        = svm if model == "svm" else knn
    return clf.predict(input_data)[0]


# ─── 8. Sample Predictions ───────────────────────────────────
print("\n📋 Sample Predictions (using SVM):")
print(f"{'─'*55}")
samples = [
    (90, 42, 43, 20.8, 82.0, 6.5, 202.9,  "rice"),
    (20, 30, 50, 28.0, 60.0, 6.8, 100.0,  "mango"),
    (40, 40, 40, 22.5, 85.0, 6.0, 250.0,  "banana"),
]
for N, P, K, temp, hum, ph, rain, actual in samples:
    predicted = predict_crop(N, P, K, temp, hum, ph, rain)
    match     = "✅" if predicted.lower() == actual.lower() else "❌"
    print(f"  {match} Predicted: {predicted:<15}  Actual: {actual}")

print(f"\n✅ All outputs saved in the 'outputs/' folder.")
print("=" * 55 + "\n")
