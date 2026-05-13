# ============================================
# Libraries
# ============================================
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from math import sqrt

from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    cross_val_predict
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor
)

from sklearn.svm import SVR

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


# ============================================
# Output Directories
# ============================================
PLOT_DIR = r'plot/Dimensionless residuary stability (canoe body)'
MODEL_DIR = r'model/Dimensionless residuary stability (canoe body)'

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================
# Load Dataset
# ============================================
def load_data(file_path):

    try:
        df = pd.read_excel(file_path)

        print("Dataset loaded successfully.")

        return df

    except FileNotFoundError:

        print("Error: File not found.")

        return None


# ============================================
# Save Model
# ============================================
def save_model(model, model_name):

    filename = (
        model_name
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )

    save_path = os.path.join(
        MODEL_DIR,
        f"{filename}.pkl"
    )

    joblib.dump(model, save_path)

    print(f"Model Saved : {save_path}")


# ============================================
# Correlation Heatmap
# ============================================
def plot_correlation(df):

    corr = df.corr()

    plt.figure(figsize=(14, 12))

    plt.imshow(corr, cmap='coolwarm')

    plt.colorbar()

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):

            plt.text(
                j,
                i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color='white' if abs(corr.iloc[i, j]) > 0.6 else 'black'
            )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    save_path = os.path.join(
        PLOT_DIR,
        'correlation_heatmap.png'
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f"Plot Saved : {save_path}")


# ============================================
# Define Models
# ============================================
def get_models():

    models = {

        'RandomForest': {
            'model': RandomForestRegressor(
                random_state=42
            ),

            'params': {
                'n_estimators': [100, 200],
                'max_depth': [None, 20],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        },

        'XGBoost': {
            'model': XGBRegressor(
                random_state=42,
                verbosity=0
            ),

            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1],
                'max_depth': [3, 5],
                'subsample': [0.8, 1.0]
            }
        },

        'LightGBM': {
            'model': LGBMRegressor(
                random_state=42
            ),

            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1],
                'num_leaves': [31, 50]
            }
        },

        'CatBoost': {
            'model': CatBoostRegressor(
                random_state=42,
                verbose=0
            ),

            'params': {
                'iterations': [100, 200],
                'learning_rate': [0.05, 0.1],
                'depth': [4, 6]
            }
        },

        'SVM': {
            'model': SVR(),

            'params': {
                'C': [1, 10],
                'kernel': ['rbf'],
                'gamma': ['scale'],
                'epsilon': [0.1]
            }
        },

        'AdaBoost': {
            'model': AdaBoostRegressor(
                random_state=42
            ),

            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1]
            }
        }
    }

    return models


# ============================================
# Train and Evaluate
# ============================================
def evaluate_models(X, y):

    cv = KFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    models = get_models()

    results = []

    predictions = {}

    for name, config in models.items():

        print(f"\nTraining {name}...")

        grid = GridSearchCV(
            estimator=config['model'],
            param_grid=config['params'],
            cv=cv,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )

        # Train
        grid.fit(X, y)

        best_model = grid.best_estimator_

        # Save Model
        save_model(best_model, name)

        # Cross Validation Prediction
        y_pred = cross_val_predict(
            best_model,
            X,
            y,
            cv=cv
        )

        mae = mean_absolute_error(y, y_pred)

        mse = mean_squared_error(y, y_pred)

        rmse = sqrt(mse)

        r2 = r2_score(y, y_pred)

        results.append({
            'Model': name,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'Best Params': grid.best_params_
        })

        predictions[name] = y_pred

        print(f"{name} Completed")

    return pd.DataFrame(results), predictions


# ============================================
# Plot Metrics
# ============================================
def plot_metrics(results_df):

    metrics = ['MAE', 'RMSE', 'R2']

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5)
    )

    for i, metric in enumerate(metrics):

        axes[i].bar(
            results_df['Model'],
            results_df[metric]
        )

        axes[i].set_title(metric)

        axes[i].tick_params(
            axis='x',
            rotation=45
        )

    plt.tight_layout()

    save_path = os.path.join(
        PLOT_DIR,
        'model_metrics.png'
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f"Plot Saved : {save_path}")


# ============================================
# Plot Predictions
# ============================================
def plot_predictions(y, predictions):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10)
    )

    axes = axes.flatten()

    for i, (name, y_pred) in enumerate(predictions.items()):

        axes[i].scatter(
            y,
            y_pred,
            marker='x'
        )

        axes[i].plot(
            [y.min(), y.max()],
            [y.min(), y.max()],
            linestyle='--'
        )

        axes[i].set_title(name)

        axes[i].set_xlabel("Actual")

        axes[i].set_ylabel("Predicted")

    plt.tight_layout()

    save_path = os.path.join(
        PLOT_DIR,
        'prediction_comparison.png'
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f"Plot Saved : {save_path}")


# ============================================
# Main
# ============================================
def main():

    file_path = (
        r'data\Dimensionless residuary stability (canoe body).xlsx'
    )

    df = load_data(file_path)

    if df is None:
        return

    # Correlation Plot
    plot_correlation(df)

    selected = [
        'Tc',
        'Aw',
        'BM',
        'angle',
        'Dimensionless Residuary Stability'
    ]

    data = df[selected]

    X = data.drop(
        columns=['Dimensionless Residuary Stability']
    )

    y = data['Dimensionless Residuary Stability']

    # Train Models
    results_df, predictions = evaluate_models(X, y)

    results_df = results_df.sort_values(
        by='R2',
        ascending=False
    )

    print("\n======================================")
    print("Model Comparison")
    print("======================================")

    print(results_df)

    # Save Results Table
    results_save_path = os.path.join(
        MODEL_DIR,
        'model_results.xlsx'
    )

    results_df.to_excel(
        results_save_path,
        index=False
    )

    print(f"\nResults Saved : {results_save_path}")

    # Plot Metrics
    plot_metrics(results_df)

    # Plot Predictions
    plot_predictions(y, predictions)

    print("\n======================================")
    print("ALL TASKS COMPLETED SUCCESSFULLY")
    print("======================================")


# ============================================
# Run Program
# ============================================
if __name__ == "__main__":
    main()