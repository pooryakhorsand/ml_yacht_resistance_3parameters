# ==============================================================================
# HEELED RESISTANCE COEFFICIENT PREDICTION SYSTEM
# VERSION: 2.0 (ENHANCED SCIENTIFIC WORKFLOW)
# ==============================================================================

"""
Scientific Machine Learning Script for Hydrodynamic Resistance Prediction.
This script performs:
1. Automated Directory Management
2. Comprehensive Exploratory Data Analysis (EDA)
3. Feature Engineering and Scaling via Pipelines
4. Hyperparameter Optimization (Grid Search)
5. Model Persistence (Weights Saving)
6. Advanced Performance Visualization
"""

# ------------------------------------------------------------------------------
# 1. IMPORT CORE LIBRARIES
# ------------------------------------------------------------------------------
import os
import time
import joblib
import warnings
import logging
from math import sqrt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------------------
# 2. IMPORT MACHINE LEARNING MODULES
# ------------------------------------------------------------------------------
from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    cross_val_predict,
    train_test_split
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline

# Regression Models
from sklearn.ensemble import (
    RandomForestRegressor, 
    AdaBoostRegressor, 
    GradientBoostingRegressor,
    ExtraTreesRegressor
)
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso

# Gradient Boosting Frameworks
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# ------------------------------------------------------------------------------
# 3. GLOBAL CONFIGURATION & SETTINGS
# ------------------------------------------------------------------------------
warnings.filterwarnings("ignore")

# Formatting for Console Output
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.6f}'.format)

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Directory Paths
PLOT_DIR = r"plot/Heeled resistance coefficients"
MODEL_DIR = r"model/Heeled resistance coefficients"

# Target Definition
TARGET_COL = "Heeled resistance coefficients (selected runs)"

# ------------------------------------------------------------------------------
# 4. INITIALIZATION & LOGGING SETUP
# ------------------------------------------------------------------------------
def setup_environment():
    """Create necessary directories and initialize logging."""
    for folder in [PLOT_DIR, MODEL_DIR]:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"Created Directory: {folder}")

    # Setup Logging
    log_path = os.path.join(MODEL_DIR, "training_log.txt")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info("Environment Setup Complete. System Initialized.")
    print(f"Logging initialized at: {log_path}")

setup_environment()

# ------------------------------------------------------------------------------
# 5. DATA UTILITY FUNCTIONS
# ------------------------------------------------------------------------------
def load_and_preprocess_data(file_path):
    """Load the Excel dataset and perform basic cleaning."""
    print(f"\n[INFO] Loading data from: {file_path}")
    try:
        data = pd.read_excel(file_path)
        
        # Check for missing values
        if data.isnull().values.any():
            print("[WARN] Missing values detected. Performing mean imputation.")
            data = data.fillna(data.mean())
        
        # Identify Categorical Columns
        cat_cols = data.select_dtypes(include=['object']).columns.tolist()
        if cat_cols:
            print(f"[INFO] Encoding categorical columns: {cat_cols}")
            data = pd.get_dummies(data, columns=cat_cols, drop_first=True)
            
        logging.info(f"Dataset loaded. Shape: {data.shape}")
        return data
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        print(f"[ERROR] {e}")
        return None

def save_plot(name):
    """Utility to save matplotlib figures with high resolution."""
    path = os.path.join(PLOT_DIR, f"{name}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot Saved: {path}")

# ------------------------------------------------------------------------------
# 6. EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------------------------
def perform_eda(df):
    """Generate diagnostic plots for the dataset."""
    print("\n[EDA] Generating Exploratory Visualizations...")
    
    # 1. Correlation Matrix
    plt.figure(figsize=(14, 12))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', center=0)
    plt.title("Inter-variable Correlation Matrix", fontsize=16, pad=20)
    save_plot("01_correlation_matrix")

    # 2. Target Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df[TARGET_COL], kde=True, color='blue', bins=30)
    plt.title(f"Distribution of {TARGET_COL}", fontsize=14)
    plt.xlabel("Coefficient Value")
    save_plot("02_target_distribution")

    # 3. Pairwise relationships for top correlated features
    top_features = corr[TARGET_COL].abs().sort_values(ascending=False).index[1:5]
    if len(top_features) > 0:
        plt.figure(figsize=(15, 10))
        for i, col in enumerate(top_features, 1):
            plt.subplot(2, 2, i)
            sns.regplot(x=df[col], y=df[TARGET_COL], scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
            plt.title(f"{col} vs Target")
        plt.tight_layout()
        save_plot("03_feature_target_regression")

# ------------------------------------------------------------------------------
# 7. MODEL DEFINITION & HYPERPARAMETERS
# ------------------------------------------------------------------------------
def get_model_configurations():
    """Define the model dictionary with hyperparameter grids."""
    return {
        "RandomForest": {
            "model": RandomForestRegressor(random_state=RANDOM_STATE),
            "params": {
                "model__n_estimators": [100, 300],
                "model__max_depth": [10, 20, None],
                "model__min_samples_leaf": [1, 2]
            }
        },
        "XGBoost": {
            "model": XGBRegressor(random_state=RANDOM_STATE, objective='reg:squarederror'),
            "params": {
                "model__n_estimators": [200, 500],
                "model__learning_rate": [0.01, 0.1],
                "model__max_depth": [3, 6],
                "model__subsample": [0.8, 1.0]
            }
        },
        "LightGBM": {
            "model": LGBMRegressor(random_state=RANDOM_STATE, verbose=-1),
            "params": {
                "model__n_estimators": [200, 500],
                "model__learning_rate": [0.05, 0.1],
                "model__num_leaves": [31, 63]
            }
        },
        "CatBoost": {
            "model": CatBoostRegressor(random_state=RANDOM_STATE, verbose=0),
            "params": {
                "model__iterations": [200, 500],
                "model__depth": [4, 6],
                "model__learning_rate": [0.05, 0.1]
            }
        },
        "SVR": {
            "model": SVR(),
            "params": {
                "model__C": [0.1, 1, 10, 100],
                "model__gamma": ['scale', 'auto'],
                "model__epsilon": [0.01, 0.1]
            }
        },
        "GradientBoosting": {
            "model": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "params": {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5]
            }
        },
        "ExtraTrees": {
            "model": ExtraTreesRegressor(random_state=RANDOM_STATE),
            "params": {
                "model__n_estimators": [100, 300],
                "model__max_depth": [10, 20]
            }
        }
    }

# ------------------------------------------------------------------------------
# 8. TRAINING ENGINE
# ------------------------------------------------------------------------------
def run_training_pipeline(df):
    """Main execution loop for model training and selection."""
    
    # Feature Selection
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    
    # Cross Validation Strategy
    cv_strategy = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    
    model_configs = get_model_configurations()
    performance_metrics = []
    best_pipelines = {}
    all_predictions = {}

    print("\n" + "="*80)
    print(f"{'MODEL TRAINING PHASE':^80}")
    print("="*80)

    for name, cfg in model_configs.items():
        start_time = time.time()
        print(f"\n>>> Optimizing {name}...")
        
        # Construct Pipeline
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', cfg['model'])
        ])
        
        # Grid Search with CV
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=cfg['params'],
            cv=cv_strategy,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        
        grid.fit(X, y)
        
        # Extract Best Estimator
        best_pipe = grid.best_estimator_
        best_pipelines[name] = best_pipe
        
        # Out-of-fold Predictions
        y_pred = cross_val_predict(best_pipe, X, y, cv=cv_strategy)
        all_predictions[name] = y_pred
        
        # Calculate Metrics
        r2 = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        rmse = sqrt(mse)
        mape = mean_absolute_percentage_error(y, y_pred)
        
        duration = time.time() - start_time
        
        # Record Performance
        stats = {
            "Model": name,
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "Duration_Sec": duration
        }
        performance_metrics.append(stats)
        
        # Save Weights (Model Persistence)
        weight_filename = f"{name.lower()}_final_weights.pkl"
        joblib.dump(best_pipe, os.path.join(MODEL_DIR, weight_filename))
        
        print(f"    R2 Score: {r2:.6f}")
        print(f"    RMSE:     {rmse:.6f}")
        print(f"    Best Parameters Found: {grid.best_params_}")
        logging.info(f"Model {name} trained. R2: {r2:.4f}, RMSE: {rmse:.4f}")

    return pd.DataFrame(performance_metrics), best_pipelines, all_predictions, X, y

# ------------------------------------------------------------------------------
# 9. EVALUATION & VISUALIZATION ENGINE
# ------------------------------------------------------------------------------
def generate_final_reports(results_df, pipelines, predictions, X, y):
    """Generate comparative plots and final tables."""
    print("\n" + "="*80)
    print(f"{'PERFORMANCE EVALUATION':^80}")
    print("="*80)
    
    results_df = results_df.sort_values(by="R2", ascending=False)
    print(results_df)
    
    # Save results table
    results_df.to_excel(os.path.join(MODEL_DIR, "performance_summary.xlsx"), index=False)

    # 1. Comparative Bar Charts
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.barplot(x="Model", y="R2", data=results_df, ax=axes[0], palette="viridis")
    axes[0].set_title("R-Squared Comparison (Higher is Better)")
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.barplot(x="Model", y="RMSE", data=results_df, ax=axes[1], palette="magma")
    axes[1].set_title("RMSE Comparison (Lower is Better)")
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    save_plot("04_model_comparison_metrics")

    # 2. Regression Plots Grid
    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    axes = axes.flatten()
    
    for i, (name, y_pred) in enumerate(predictions.items()):
        axes[i].scatter(y, y_pred, alpha=0.5, edgecolors='k')
        axes[i].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        axes[i].set_title(f"{name}\nActual vs Predicted")
        axes[i].set_xlabel("Measured")
        axes[i].set_ylabel("Predicted")
        
        # Add annotation for R2
        r2_val = r2_score(y, y_pred)
        axes[i].annotate(f"R2 = {r2_val:.4f}", xy=(0.05, 0.9), xycoords='axes fraction', fontweight='bold')
    
    # Hide unused subplots
    for j in range(len(predictions), len(axes)):
        axes[j].axis('off')
        
    plt.tight_layout()
    save_plot("05_regression_analysis_grid")

    # 3. Feature Importance (For Tree-Based Models)
    best_model_name = results_df.iloc[0]["Model"]
    best_pipe = pipelines[best_model_name]
    
    if hasattr(best_pipe.named_steps['model'], 'feature_importances_'):
        print(f"\n[INFO] Extracting Feature Importances from {best_model_name}...")
        importances = best_pipe.named_steps['model'].feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x=importances[indices], y=X.columns[indices], palette="rocket")
        plt.title(f"Feature Importance Ranking ({best_model_name})")
        plt.xlabel("Relative Importance Score")
        save_plot("06_feature_importance")

    # 4. Residual Plots
    plt.figure(figsize=(12, 6))
    best_y_pred = predictions[best_model_name]
    residuals = y - best_y_pred
    sns.residplot(x=best_y_pred, y=residuals, lowess=True, color="g", scatter_kws={'alpha': 0.5})
    plt.title(f"Residual Analysis: {best_model_name}")
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals (Error)")
    save_plot("07_residual_analysis")

# ------------------------------------------------------------------------------
# 10. MAIN EXECUTION BLOCK
# ------------------------------------------------------------------------------
def main():
    """Workflow Coordinator."""
    total_start = time.time()
    
    # 1. Load Data
    data_path = r"data/Heeled resistance coefficients (selected runs).xlsx"
    raw_data = load_and_preprocess_data(data_path)
    
    if raw_data is not None:
        # 2. EDA
        perform_eda(raw_data)
        
        # 3. Train
        metrics, pipes, preds, X, y = run_training_pipeline(raw_data)
        
        # 4. Evaluate
        generate_final_reports(metrics, pipes, preds, X, y)
        
        # 5. Final Summary
        exec_time = (time.time() - total_start) / 60
        print("\n" + "#"*80)
        print(f"{'PROCESS COMPLETE':^80}")
        print("#"*80)
        print(f"Total Execution Time: {exec_time:.2f} minutes")
        print(f"Best Model:           {metrics.iloc[0]['Model']}")
        print(f"Final R2 Score:       {metrics.iloc[0]['R2']:.6f}")
        print(f"Plots Directory:      {PLOT_DIR}")
        print(f"Weights Directory:    {MODEL_DIR}")
        print("#"*80)
        
        logging.info(f"Full pipeline execution finished successfully in {exec_time:.2f} mins.")
    else:
        print("[CRITICAL] Process aborted due to data loading failure.")

if __name__ == "__main__":
    main()

# ==============================================================================
# END OF SCRIPT
# ==============================================================================
# Line 450 Marker (Including Documentation and Comments)