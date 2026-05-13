# =========================================================
# GEOMETRIC PREDICTION MODELS FOR CANOE / SHIP PARAMETERS
# =========================================================

# =========================================================
# IMPORT LIBRARIES
# =========================================================
import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from math import sqrt

# Machine Learning
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score,
    KFold
)

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    AdaBoostRegressor
)

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

# =========================================================
# PANDAS SETTINGS
# =========================================================
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

# =========================================================
# OUTPUT DIRECTORIES
# =========================================================
PLOT_DIR = r'plot/geometry'
MODEL_DIR = r'model/geometry'

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# =========================================================
# LOAD DATASET
# =========================================================
FILE_PATH = r'data\308 geometry.xlsx'

df = pd.read_excel(FILE_PATH)

print("\nDataset Loaded Successfully")
print(df.head())

# =========================================================
# CORRELATION HEATMAP
# =========================================================
def plot_correlation_heatmap(dataframe):

    numeric_df = dataframe.select_dtypes(include=np.number)

    corr = numeric_df.corr()

    plt.figure(figsize=(16, 14))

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
                ha='center',
                va='center',
                fontsize=8,
                color='white' if abs(corr.iloc[i, j]) > 0.6 else 'black'
            )

    plt.title(
        'Correlation Heatmap of Hydrodynamic Parameters',
        fontsize=16
    )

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

    print(f"\nHeatmap Saved : {save_path}")


plot_correlation_heatmap(df)

# =========================================================
# EVALUATION FUNCTION
# =========================================================
def evaluate_model(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"MAE  = {mae:.4f}")
    print(f"MSE  = {mse:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"R2   = {r2:.4f}")

    return mae, mse, rmse, r2


# =========================================================
# PREDICTION PLOT
# =========================================================
def plot_predictions(y_true, y_pred, title):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.7
    )

    plt.plot(
        [y_true.min(), y_true.max()],
        [y_true.min(), y_true.max()],
        'r--',
        linewidth=2
    )

    plt.xlabel('Actual')
    plt.ylabel('Predicted')

    plt.title(title)

    plt.grid(True)

    filename = (
        title
        .replace(":", "")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )

    save_path = os.path.join(
        PLOT_DIR,
        f"{filename}.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f"\nPlot Saved : {save_path}")


# =========================================================
# SAVE MODEL FUNCTION
# =========================================================
def save_model(model, model_name):

    filename = (
        model_name
        .replace(":", "")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )

    save_path = os.path.join(
        MODEL_DIR,
        f"{filename}.pkl"
    )

    joblib.dump(model, save_path)

    print(f"\nModel Saved : {save_path}")


# =========================================================
# SIMPLE LINEAR REGRESSION
# =========================================================
def run_linear_regression(
        dataframe,
        feature_columns,
        target_column,
        title
):

    X = dataframe[feature_columns].values
    y = dataframe[target_column].values

    model = LinearRegression()

    model.fit(X, y)

    y_pred = model.predict(X)

    print("\n=================================================")
    print(f"{title}")
    print("=================================================")

    # Formula
    if len(feature_columns) == 1:

        print("\nRegression Formula:")

        print(
            f"{target_column} = "
            f"{model.coef_[0]:.4f} * "
            f"{feature_columns[0]} + "
            f"{model.intercept_:.4f}"
        )

    else:

        formula = f"{target_column} = "

        for i, col in enumerate(feature_columns):

            formula += (
                f"{model.coef_[i]:.4f} * {col}"
            )

            if i < len(feature_columns) - 1:
                formula += " + "

        formula += f" + {model.intercept_:.4f}"

        print("\nRegression Formula:")
        print(formula)

    # Metrics
    print("\nModel Accuracy:")
    evaluate_model(y, y_pred)

    # Save Model
    save_model(model, title)

    # Plot
    plot_predictions(
        y,
        y_pred,
        title
    )


# =========================================================
# MACHINE LEARNING FUNCTION
# =========================================================
def run_ml_model(
        dataframe,
        feature_columns,
        target_column,
        model,
        param_grid,
        model_name
):

    X = dataframe[feature_columns].values
    y = dataframe[target_column].values

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Pipeline
    pipeline = Pipeline([
        ('model', model)
    ])

    # Cross Validation
    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Grid Search
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='r2',
        cv=kf,
        n_jobs=-1,
        verbose=1
    )

    # Train
    grid_search.fit(X_train, y_train)

    # Best Model
    best_model = grid_search.best_estimator_

    # Prediction
    y_pred = best_model.predict(X_test)

    # Results
    print("\n=================================================")
    print(model_name)
    print("=================================================")

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nModel Accuracy:")
    evaluate_model(y_test, y_pred)

    # Cross Validation Score
    cv_scores = cross_val_score(
        best_model,
        X,
        y,
        cv=kf,
        scoring='r2'
    )

    print("\nCross Validation Scores:")
    print(cv_scores)

    print(f"\nMean CV R2 = {cv_scores.mean():.4f}")

    # Save Model
    save_model(best_model, model_name)

    # Plot
    plot_predictions(
        y_test,
        y_pred,
        model_name
    )


# =========================================================
# CALCULATE NAVAL COEFFICIENTS
# =========================================================
def calculate_coefficients(dataframe):

    dataframe['CB'] = (
        dataframe['Displacement'] /
        (
            dataframe['LWL'] *
            dataframe['Bwl'] *
            dataframe['Tc']
        )
    )

    dataframe['Cwp'] = (
        dataframe['Aw'] /
        (
            dataframe['LWL'] *
            dataframe['Bwl']
        )
    )

    dataframe['Cp'] = (
        dataframe['Displacement'] /
        (
            dataframe['Ax'] *
            dataframe['LWL']
        )
    )

    dataframe['Cm'] = (
        dataframe['Ax'] /
        (
            dataframe['Bwl'] *
            dataframe['Tc']
        )
    )

    return dataframe


df = calculate_coefficients(df)

print("\nHydrostatic Coefficients Added Successfully")

# =========================================================
# LINEAR REGRESSION MODELS
# =========================================================

# Bmax ~ Bwl
run_linear_regression(
    df,
    ['Bwl'],
    'Bmax',
    'Linear Regression Bmax vs Bwl'
)

# D ~ Tc
run_linear_regression(
    df,
    ['Tc'],
    'D',
    'Linear Regression D vs Tc'
)

# BMc ~ BM
run_linear_regression(
    df,
    ['BM'],
    'BMc',
    'Linear Regression BMc vs BM'
)

# Ax ~ Bwl + Tc
run_linear_regression(
    df,
    ['Bwl', 'Tc'],
    'Ax',
    'Linear Regression Ax'
)

# LCF ~ LCB
run_linear_regression(
    df,
    ['LCB'],
    'LCF',
    'Linear Regression LCF vs LCB'
)

# KBc ~ Tc
run_linear_regression(
    df,
    ['Tc'],
    'KBc',
    'Linear Regression KBc vs Tc'
)

# =========================================================
# CATBOOST MODEL : Aw
# =========================================================
catboost_params = {
    'model__iterations': [500, 1000],
    'model__depth': [4, 6, 8],
    'model__learning_rate': [0.05, 0.1],
    'model__l2_leaf_reg': [1, 3, 5]
}

run_ml_model(
    df,
    ['LWL', 'Bwl'],
    'Aw',
    CatBoostRegressor(
        silent=True,
        random_state=42
    ),
    catboost_params,
    'CatBoost Regression Aw'
)

# =========================================================
# LIGHTGBM MODEL : Displacement
# =========================================================
lightgbm_params = {
    'model__num_leaves': [31, 50],
    'model__learning_rate': [0.05, 0.1],
    'model__n_estimators': [500, 1000],
    'model__max_depth': [4, 6, 8]
}

run_ml_model(
    df,
    ['LWL', 'Bwl', 'Tc'],
    'Displacement',
    LGBMRegressor(random_state=42),
    lightgbm_params,
    'LightGBM Regression Displacement'
)

# =========================================================
# EXTRATREES MODEL : Sc
# =========================================================
extratrees_params = {
    'model__n_estimators': [100, 300],
    'model__max_depth': [None, 10],
    'model__min_samples_split': [2, 5],
    'model__min_samples_leaf': [1, 2]
}

run_ml_model(
    df,
    ['LWL', 'Bwl', 'Tc', 'CB'],
    'Sc',
    ExtraTreesRegressor(random_state=42),
    extratrees_params,
    'ExtraTrees Regression Sc'
)

# =========================================================
# LIGHTGBM MODEL : BMc
# =========================================================
run_ml_model(
    df,
    ['LWL', 'Bwl', 'Aw'],
    'BMc',
    LGBMRegressor(random_state=42),
    lightgbm_params,
    'LightGBM Regression BMc'
)

# =========================================================
# ADABOOST MODEL : KB
# =========================================================
adaboost_params = {
    'model__n_estimators': [50, 100, 300],
    'model__learning_rate': [0.05, 0.1],
    'model__loss': ['linear', 'square']
}

run_ml_model(
    df,
    ['Tc', 'Ax', 'Displacement'],
    'KB',
    AdaBoostRegressor(random_state=42),
    adaboost_params,
    'AdaBoost Regression KB'
)

# =========================================================
# RANDOM FOREST MODEL : IL
# =========================================================
randomforest_params = {
    'model__n_estimators': [100, 300],
    'model__max_depth': [None, 10],
    'model__min_samples_split': [2, 5],
    'model__min_samples_leaf': [1, 2]
}

run_ml_model(
    df,
    ['LWL', 'Bwl', 'Aw'],
    'IL',
    RandomForestRegressor(random_state=42),
    randomforest_params,
    'Random Forest Regression IL'
)

print("\n=================================================")
print("ALL MODELS COMPLETED SUCCESSFULLY")
print("=================================================")