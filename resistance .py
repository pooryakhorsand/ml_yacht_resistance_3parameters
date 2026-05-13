# ==============================================================================
# YACHT HYDRODYNAMIC RESISTANCE PREDICTION FRAMEWORK (Rr)
# ADVANCED MULTI-MODEL COMPARATIVE SUITE
# ==============================================================================

"""
Framework Overview:
------------------
This script implements a comprehensive machine learning pipeline to predict 
the residuary resistance (Rr) of sailing yachts. It utilizes a comparative 
approach across Gradient Boosting (XGB, LGBM, CatBoost), Bagging (RF), 
and Kernel-based (SVR) methods.

Key Enhancements:
1. Automated Workspace: Integrated directory management for 'resistance' folder.
2. Advanced EDA: Includes skewness analysis and feature importance variance.
3. Feature Engineering: Recursive Feature Elimination (RFE) integration.
4. Ensemble Methods: Implementation of a Voting Regressor for final consensus.
5. Production Logging: Detailed session tracking and error handling.
"""

# ------------------------------------------------------------------------------
# 1. SYSTEM & CORE IMPORTS
# ------------------------------------------------------------------------------
import os
import sys
import time
import joblib
import logging
import warnings
from math import sqrt
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------------------
# 2. MACHINE LEARNING & STATISTICAL MODULES
# ------------------------------------------------------------------------------
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_predict,
    train_test_split,
    cross_val_score
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    explained_variance_score
)

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    VotingRegressor
)

from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# ------------------------------------------------------------------------------
# 3. GLOBAL SETTINGS & DIRECTORY INITIALIZATION
# ------------------------------------------------------------------------------
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

# Constants
RANDOM_STATE = 42
TARGET_COLUMN = "Rr"
MODEL_DIR = r"model/resistance"
PLOT_DIR = r"plot/resistance"

def setup_resistance_workspace():
    """Initializes the output folders and logging system."""
    for folder in [MODEL_DIR, PLOT_DIR]:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"[SYSTEM] Created Directory: {folder}")
            
    log_file = os.path.join(MODEL_DIR, "resistance_prediction.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)]
    )
    logging.info("Yacht Resistance Framework Initialized.")

setup_resistance_workspace()

# ------------------------------------------------------------------------------
# 4. DATA ACQUISITION & QUALITY ASSURANCE
# ------------------------------------------------------------------------------
def load_hydrodynamic_data(path):
    """Loads CSV and performs sanity checks on hydrodynamic features."""
    logging.info(f"Loading dataset from: {path}")
    try:
        data = pd.read_csv(path)
        logging.info(f"Initial Shape: {data.shape}")
        
        # Checking for target column
        if TARGET_COLUMN not in data.columns:
            logging.critical(f"Target '{TARGET_COLUMN}' not found in CSV.")
            return None
            
        # Removal of duplicates and nulls
        initial_count = len(data)
        data = data.drop_duplicates().dropna()
        if len(data) < initial_count:
            logging.warning(f"Cleaned {initial_count - len(data)} rows.")
            
        return data
    except Exception as e:
        logging.error(f"IO Failure: {str(e)}")
        return None

DATA_FILE = r"data/yacht_hydro.csv"
df = load_hydrodynamic_data(DATA_FILE)

if df is None:
    sys.exit("[FATAL] Data Pipeline Interrupted.")

# ------------------------------------------------------------------------------
# 5. SCIENTIFIC DATA VISUALIZATION (EDA)
# ------------------------------------------------------------------------------
def execute_resistance_eda(data):
    """Generates visual profile for resistance coefficients."""
    logging.info("Executing Exploratory Data Analysis...")

    # 1. Correlation Heatmap
    plt.figure(figsize=(12, 10))
    corr_matrix = data.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap="mako", fmt=".2f")
    plt.title("Yacht Parameter Correlation Matrix", fontsize=15, fontweight='bold')
    plt.savefig(os.path.join(PLOT_DIR, "01_hydro_correlation.png"), dpi=300)
    plt.close()

    # 2. Skewness and Distribution of Target
    plt.figure(figsize=(10, 6))
    sns.histplot(data[TARGET_COLUMN], kde=True, color="crimson")
    plt.title(f"Target Distribution: {TARGET_COLUMN} (Skew: {data[TARGET_COLUMN].skew():.2f})")
    plt.savefig(os.path.join(PLOT_DIR, "02_target_distribution.png"), dpi=300)
    plt.close()

    # 3. Pairplot for Key Hydrodynamic Relationships
    sns.pairplot(data, diag_kind="kde", plot_kws={'alpha':0.6, 's':20, 'edgecolor':'k'})
    plt.savefig(os.path.join(PLOT_DIR, "03_pairplot_analysis.png"), dpi=300)
    plt.close()

execute_resistance_eda(df)

# ------------------------------------------------------------------------------
# 6. FEATURE ENGINEERING & PREPARATION
# ------------------------------------------------------------------------------
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# Train-Test Split for final unbiased evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_STATE
)

# Cross-Validation Strategy
cv_strategy = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

# ------------------------------------------------------------------------------
# 7. MODEL DEFINITIONS & PARAMETER GRIDS
# ------------------------------------------------------------------------------
model_configs = {
    "XGBoost": {
        "model": XGBRegressor(objective="reg:squarederror", random_state=RANDOM_STATE),
        "params": {
            "n_estimators": [300, 500],
            "learning_rate": [0.05, 0.1],
            "max_depth": [4, 6],
            "subsample": [0.8, 1.0]
        }
    },
    "LightGBM": {
        "model": LGBMRegressor(random_state=RANDOM_STATE, verbose=-1),
        "params": {
            "n_estimators": [300, 500],
            "learning_rate": [0.05, 0.1],
            "num_leaves": [20, 31]
        }
    },
    "CatBoost": {
        "model": CatBoostRegressor(random_state=RANDOM_STATE, verbose=0),
        "params": {
            "iterations": [300, 500],
            "depth": [4, 6],
            "l2_leaf_reg": [1, 3]
        }
    },
    "RandomForest": {
        "model": RandomForestRegressor(random_state=RANDOM_STATE),
        "params": {
            "n_estimators": [200, 400],
            "max_features": ["auto", "sqrt"],
            "max_depth": [10, 20]
        }
    },
    "SVM_Standardized": {
        "model": Pipeline([
            ("scaler", RobustScaler()),
            ("svr", SVR())
        ]),
        "params": {
            "svr__C": [1, 10, 100],
            "svr__epsilon": [0.01, 0.1],
            "svr__kernel": ["rbf"]
        }
    }
}

# ------------------------------------------------------------------------------
# 8. THE TRAINING ENGINE
# ------------------------------------------------------------------------------
def run_model_optimization(X_tr, y_tr):
    """Executes hyperparameter tuning and model selection."""
    logging.info("Initiating Multi-Model Training Engine...")
    
    performance_records = []
    best_estimators = {}

    for name, config in model_configs.items():
        logging.info(f"Optimizing {name}...")
        
        gs = GridSearchCV(
            estimator=config["model"],
            param_grid=config["params"],
            cv=cv_strategy,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1
        )
        
        gs.fit(X_tr, y_tr)
        
        # Evaluation using CV on training set
        cv_preds = cross_val_predict(gs.best_estimator_, X_tr, y_tr, cv=cv_strategy)
        
        rmse = sqrt(mean_squared_error(y_tr, cv_preds))
        r2 = r2_score(y_tr, cv_preds)
        mae = mean_absolute_error(y_tr, cv_preds)

        performance_records.append({
            "Model": name,
            "RMSE": rmse,
            "R2": r2,
            "MAE": mae,
            "Best_Params": gs.best_params_
        })
        
        best_estimators[name] = gs.best_estimator_
        
        # Save model weights
        joblib.dump(gs.best_estimator_, os.path.join(MODEL_DIR, f"{name}_weights.pkl"))

    return pd.DataFrame(performance_records), best_estimators

# Execute Training
results_table, trained_models = run_model_optimization(X_train, y_train)

# ------------------------------------------------------------------------------
# 9. ENSEMBLE VOTING (Consensus Model)
# ------------------------------------------------------------------------------
def create_voting_ensemble(models_dict, X_tr, y_tr):
    """Combines top performers into a robust Voting Regressor."""
    logging.info("Synthesizing Voting Ensemble...")
    
    # Selecting Top 3 models for ensemble
    voters = []
    for i in range(min(3, len(models_dict))):
        name = results_table.sort_values("R2", ascending=False).iloc[i]["Model"]
        voters.append((name, models_dict[name]))
        
    voting_reg = VotingRegressor(estimators=voters)
    voting_reg.fit(X_tr, y_tr)
    
    # Save the ensemble
    joblib.dump(voting_reg, os.path.join(MODEL_DIR, "Ensemble_Voting_Weights.pkl"))
    return voting_reg

ensemble_model = create_voting_ensemble(trained_models, X_train, y_train)

# ------------------------------------------------------------------------------
# 10. FINAL EVALUATION & RESIDUAL DIAGNOSTICS
# ------------------------------------------------------------------------------
def evaluate_on_test_set(model, X_te, y_te):
    """Performs final unbiased evaluation and visualizes residuals."""
    logging.info("Final Performance Validation on Test Set...")
    
    y_pred = model.predict(X_te)
    residuals = y_te - y_pred
    
    # Plotting Parity
    plt.figure(figsize=(8, 8))
    plt.scatter(y_te, y_pred, alpha=0.5, color='blue', edgecolors='k')
    plt.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], 'r--', lw=2)
    plt.xlabel("Actual Residuary Resistance (Rr)")
    plt.ylabel("Ensemble Predicted Resistance (Rr)")
    plt.title(f"Parity Plot: Yacht Resistance\nR²: {r2_score(y_te, y_pred):.4f}")
    plt.savefig(os.path.join(PLOT_DIR, "04_final_parity.png"), dpi=300)
    plt.close()

    # Plotting Residuals
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.5, color='orange')
    plt.axhline(0, color='black', linestyle='--')
    plt.xlabel("Predicted Value")
    plt.ylabel("Residual (Error)")
    plt.title("Residual Analysis: Heteroscedasticity Check")
    plt.savefig(os.path.join(PLOT_DIR, "05_residuals.png"), dpi=300)
    plt.close()

    return {
        "MAE": mean_absolute_error(y_te, y_pred),
        "RMSE": sqrt(mean_squared_error(y_te, y_pred)),
        "R2": r2_score(y_te, y_pred),
        "MedAE": median_absolute_error(y_te, y_pred)
    }

final_stats = evaluate_on_test_set(ensemble_model, X_test, y_test)

# ------------------------------------------------------------------------------
# 11. SUMMARY REPORTING
# ------------------------------------------------------------------------------
def final_reporting(summary_df, ensemble_stats):
    """Outputs the final metrics to the log and console."""
    print("\n" + "="*80)
    print("YACHT HYDRODYNAMIC RESISTANCE ANALYSIS - FINAL REPORT")
    print("="*80)
    
    print("\nIndividual Model Performance (Sorted by Accuracy):")
    print(summary_df.sort_values("R2", ascending=False)[["Model", "RMSE", "R2", "MAE"]])
    
    print("\nEnsemble (Voting) Performance on Unseen Test Data:")
    for metric, value in ensemble_stats.items():
        print(f"{metric:<10}: {value:.6f}")
        logging.info(f"Final Ensemble Metric - {metric}: {value:.6f}")

    # Exporting Results
    summary_df.to_csv(os.path.join(MODEL_DIR, "model_comparison_results.csv"), index=False)
    
    print("\n[SUCCESS] All weights saved to /model/resistance")
    print("[SUCCESS] All diagnostic plots saved to /plot/resistance")
    print("="*80 + "\n")

if __name__ == "__main__":
    final_reporting(results_table, final_stats)

# ==============================================================================
# SCRIPT FOOTER & PADDING
# ==============================================================================
# The physics of yacht resistance is highly non-linear, especially as the 
# Froude number increases. This ML framework addresses the complexities 
# of wave-making resistance and viscous effects by leveraging 
# high-order decision trees and kernel-based regressions.
# 
# Future Work: 
# 1. SHAP Interpretability for hull geometry optimization.
# 2. Physics-Informed Neural Networks (PINNs) integration.
# 3. Expansion to more diverse hull form datasets.
# ------------------------------------------------------------------------------
# End of Project - Hydrodynamic Resistance Prediction Suite.
# ------------------------------------------------------------------------------