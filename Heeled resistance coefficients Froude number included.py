# ==========================================================
# Heeled Resistance Coefficients (Froude Number Included)
# Complete Machine Learning Workflow
# With Automatic Plot and Model Saving
# ==========================================================

# -----------------------------
# Import Required Libraries
# -----------------------------
import os
import joblib
import warnings

from math import sqrt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    GridSearchCV,
    cross_val_predict,
    KFold
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor
)

from sklearn.svm import SVR

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


# -----------------------------
# General Settings
# -----------------------------
warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

RANDOM_STATE = 42


# ==========================================================
# Output Directories
# ==========================================================
PLOT_DIR = (
    r"plot/Heeled Resistance Coefficients "
    r"(Froude Number Included)"
)

MODEL_DIR = (
    r"model/Heeled Resistance Coefficients "
    r"(Froude Number Included)"
)

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================================
# Utility Functions
# ==========================================================
def clean_filename(name):

    return (
        name
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "")
        .replace(" ", "_")
    )


def save_model(model, model_name):

    filename = clean_filename(model_name)

    save_path = os.path.join(
        MODEL_DIR,
        f"{filename}.pkl"
    )

    joblib.dump(model, save_path)

    print(f"Model Saved : {save_path}")


def save_plot(plot_name):

    filename = clean_filename(plot_name)

    save_path = os.path.join(
        PLOT_DIR,
        f"{filename}.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Plot Saved : {save_path}")


# ==========================================================
# Load Dataset
# ==========================================================
file_path = (
    r"data/Heeled resistance coefficients "
    r"Froude number included.xlsx"
)

df = pd.read_excel(file_path)

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())


# ==========================================================
# Correlation Heatmap
# ==========================================================
corr_matrix = df.corr(numeric_only=True)

plt.figure(figsize=(16, 14))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    annot_kws={"size": 8}
)

plt.title(
    "Correlation Heatmap of Hydrodynamic Parameters",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

save_plot("correlation_heatmap")


# ==========================================================
# Define Features and Target
# ==========================================================
target_column = (
    "Heeled resistance coefficients "
    "Froude number included"
)

X = df.drop(columns=[target_column])

y = df[target_column]

print("\nFeature Matrix Shape:", X.shape)

print("Target Vector Shape:", y.shape)


# ==========================================================
# Cross Validation Strategy
# ==========================================================
cv = KFold(
    n_splits=10,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ==========================================================
# Machine Learning Models
# ==========================================================
models = {

    "RandomForest": {
        "model": RandomForestRegressor(
            random_state=RANDOM_STATE
        ),

        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 20],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2]
        }
    },

    "XGBoost": {
        "model": XGBRegressor(
            random_state=RANDOM_STATE,
            verbosity=0
        ),

        "params": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
            "model__subsample": [0.8, 1.0]
        }
    },

    "LightGBM": {
        "model": LGBMRegressor(
            random_state=RANDOM_STATE
        ),

        "params": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__num_leaves": [31, 50]
        }
    },

    "CatBoost": {
        "model": CatBoostRegressor(
            random_state=RANDOM_STATE,
            verbose=0
        ),

        "params": {
            "model__iterations": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__depth": [4, 6]
        }
    },

    "SVM": {
        "model": SVR(),

        "params": {
            "model__C": [1, 10],
            "model__kernel": ["rbf"],
            "model__gamma": ["scale"],
            "model__epsilon": [0.1]
        }
    },

    "AdaBoost": {
        "model": AdaBoostRegressor(
            random_state=RANDOM_STATE
        ),

        "params": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1]
        }
    }
}


# ==========================================================
# Model Training and Evaluation
# ==========================================================
results = []

predictions = {}

for model_name, config in models.items():

    print(f"\nTraining {model_name} ...")

    # Define Pipeline with Scaler
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", config["model"])
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=config["params"],
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=-1
    )

    # Train Model
    grid_search.fit(X, y)

    # Best Model
    best_model = grid_search.best_estimator_

    # Save Best Model
    save_model(best_model, model_name)

    # Cross-Validated Predictions
    y_pred = cross_val_predict(
        best_model,
        X,
        y,
        cv=cv
    )

    # Evaluation Metrics
    mae = mean_absolute_error(y, y_pred)

    mse = mean_squared_error(y, y_pred)

    rmse = sqrt(mse)

    r2 = r2_score(y, y_pred)

    # Store Results
    results.append({
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Best Parameters": grid_search.best_params_
    })

    predictions[model_name] = y_pred

    print(f"{model_name} Completed")


# ==========================================================
# Results Table
# ==========================================================
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2",
    ascending=False
)

print("\n===================================================")
print("Model Comparison")
print("===================================================\n")

print(results_df)


# ==========================================================
# Save Results Table
# ==========================================================
results_excel_path = os.path.join(
    MODEL_DIR,
    "model_results.xlsx"
)

results_df.to_excel(
    results_excel_path,
    index=False
)

print(f"\nResults Saved : {results_excel_path}")


# ==========================================================
# Plot 1: Evaluation Metrics Comparison
# ==========================================================
metrics_to_plot = ["MAE", "RMSE", "R2"]

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 5)
)

for i, metric in enumerate(metrics_to_plot):

    axes[i].bar(
        results_df["Model"],
        results_df[metric]
    )

    axes[i].set_title(
        metric,
        fontsize=14,
        fontweight="bold"
    )

    axes[i].set_xlabel("Model")

    axes[i].set_ylabel(metric)

    axes[i].tick_params(
        axis="x",
        rotation=45
    )

    axes[i].grid(
        linestyle="--",
        alpha=0.5
    )

plt.suptitle(
    "Comparison of Evaluation Metrics Across Models",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])

save_plot("evaluation_metrics_comparison")


# ==========================================================
# Plot 2: Actual vs Predicted
# ==========================================================
fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 10)
)

axes = axes.flatten()

for i, (model_name, y_pred) in enumerate(predictions.items()):

    axes[i].scatter(
        y,
        y_pred,
        marker="x",
        alpha=0.6
    )

    axes[i].plot(
        [y.min(), y.max()],
        [y.min(), y.max()],
        linestyle="--",
        color="red",
        linewidth=2
    )

    axes[i].set_title(
        model_name,
        fontsize=13,
        fontweight="bold"
    )

    axes[i].set_xlabel("Actual Values")

    axes[i].set_ylabel("Predicted Values")

    axes[i].grid(
        linestyle="--",
        alpha=0.5
    )

plt.suptitle(
    "Actual vs Predicted Values for All Models",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])

save_plot("actual_vs_predicted")


# ==========================================================
# Best Model Summary
# ==========================================================
best_model_name = results_df.iloc[0]["Model"]

best_r2 = results_df.iloc[0]["R2"]

print("\n===================================================")
print("Best Performing Model")
print("===================================================\n")

print(f"Model : {best_model_name}")

print(f"R²    : {best_r2:.4f}")


# ==========================================================
# Completed
# ==========================================================
print("\n===================================================")
print("ALL TASKS COMPLETED SUCCESSFULLY")
print("===================================================")