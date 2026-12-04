"""
CodeAlpha Data Science Internship - Task 3
Car Price Prediction with Machine Learning

Predicts the selling price (in lakhs INR) of a used vehicle from its features.
Workflow: load -> clean -> EDA -> feature engineering -> model comparison
-> hyper-parameter tuning -> evaluation on unseen data -> save model.

Run:  python car_price_prediction.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler)

from car_features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                          RAW_COLUMNS, add_features)

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------------
# 1. Load and clean
# ----------------------------------------------------------------------------
def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "car_data.csv")
    print("=" * 70)
    print("DATA OVERVIEW")
    print("=" * 70)
    print(f"Raw shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    dupes = int(df.duplicated().sum())
    print(f"Duplicate rows: {dupes} (removed)")
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Clean shape: {df.shape}")
    print("\n" + df.describe().round(2).to_string())
    return df


# ----------------------------------------------------------------------------
# 2. Exploratory data analysis
# ----------------------------------------------------------------------------
def explore(df: pd.DataFrame) -> None:
    feats = add_features(df)
    eda = df.copy()
    eda["Vehicle_Type"] = feats["Vehicle_Type"]
    eda["Car_Age"] = feats["Car_Age"]
    print("\nVehicle types:\n", eda["Vehicle_Type"].value_counts().to_string())
    print("\nAverage selling price (lakhs) by vehicle type:\n",
          eda.groupby("Vehicle_Type")["Selling_Price"].mean().round(2)
          .to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(eda["Selling_Price"], bins=30, kde=True, ax=axes[0],
                 color="steelblue")
    axes[0].set_title("Selling Price Distribution (right-skewed)")
    axes[0].set_xlabel("Selling price (lakhs)")
    sns.histplot(np.log1p(eda["Selling_Price"]), bins=30, kde=True,
                 ax=axes[1], color="seagreen")
    axes[1].set_title("After log transform (more symmetric)")
    axes[1].set_xlabel("log(1 + selling price)")
    plt.tight_layout()
    plt.savefig(ROOT / "01_price_distribution.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.scatterplot(data=eda, x="Present_Price", y="Selling_Price",
                    hue="Vehicle_Type", alpha=0.7, ax=axes[0])
    axes[0].set_title("Present Price vs Selling Price")
    sns.boxplot(data=eda, x="Car_Age", y="Selling_Price", ax=axes[1],
                color="lightsteelblue")
    axes[1].set_title("Selling Price by Car Age (years)")
    sns.boxplot(data=eda, x="Fuel_Type", y="Selling_Price", hue="Fuel_Type",
                legend=False, ax=axes[2], palette="Set2")
    axes[2].set_title("Selling Price by Fuel Type")
    plt.tight_layout()
    plt.savefig(ROOT / "02_price_relationships.png", dpi=150)
    plt.close()

    num = eda[["Selling_Price", "Present_Price", "Driven_kms", "Car_Age",
               "Owner"]]
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(ROOT / "03_correlation_heatmap.png", dpi=150)
    plt.close()
    print("\nCorrelation with Selling_Price:\n",
          num.corr()["Selling_Price"].drop("Selling_Price").round(3)
          .to_string())


# ----------------------------------------------------------------------------
# 3. Modelling
# ----------------------------------------------------------------------------
def make_pipeline(regressor) -> TransformedTargetRegressor:
    """raw columns -> feature engineering -> scale/one-hot -> model.

    The target is log-transformed because prices are right-skewed; predictions
    are converted back to lakhs automatically.
    """
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=5), CATEGORICAL_FEATURES),
    ])
    pipe = Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", prep),
        ("model", regressor),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p,
                                      inverse_func=np.expm1)


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {"R2": r2_score(y, pred),
            "MAE": mean_absolute_error(y, pred),
            "RMSE": np.sqrt(mean_squared_error(y, pred))}


def main() -> None:
    df = load_and_clean()
    explore(df)

    X, y = df[RAW_COLUMNS], df["Selling_Price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"\nTrain: {len(X_train)} rows | Test: {len(X_test)} rows")

    candidates = {
        "Baseline (mean)": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.001, max_iter=10000),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=RANDOM_STATE),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("\n" + "=" * 70)
    print("MODEL COMPARISON - 5-fold CV on training data (R2 score)")
    print("=" * 70)
    rows = []
    for name, reg in candidates.items():
        scores = cross_val_score(make_pipeline(reg), X_train, y_train,
                                 cv=cv, scoring="r2")
        rows.append({"Model": name, "CV_R2_mean": scores.mean(),
                     "CV_R2_std": scores.std()})
        print(f"{name:<20} R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    # ---- Hyper-parameter tuning for the two tree-based models ----
    print("\n" + "=" * 70)
    print("HYPER-PARAMETER TUNING (GridSearchCV, 5-fold)")
    print("=" * 70)
    grids = {
        "Random Forest (tuned)": (
            RandomForestRegressor(random_state=RANDOM_STATE),
            {"model__regressor__n_estimators": [200, 400],
             "model__regressor__max_depth": [None, 8, 12],
             "model__regressor__min_samples_leaf": [1, 2, 4]}),
        "Gradient Boosting (tuned)": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"model__regressor__n_estimators": [200, 400],
             "model__regressor__learning_rate": [0.03, 0.05, 0.1],
             "model__regressor__max_depth": [2, 3, 4],
             "model__regressor__subsample": [0.8, 1.0]}),
    }
    tuned = {}
    for name, (reg, grid) in grids.items():
        # TransformedTargetRegressor nests the pipeline under `regressor`
        full_grid = {k.replace("model__regressor__",
                               "regressor__model__"): v
                     for k, v in grid.items()}
        gs = GridSearchCV(make_pipeline(reg), full_grid, cv=cv,
                          scoring="r2", n_jobs=-1)
        gs.fit(X_train, y_train)
        tuned[name] = gs.best_estimator_
        rows.append({"Model": name, "CV_R2_mean": gs.best_score_,
                     "CV_R2_std": np.nan})
        print(f"{name:<28} best CV R2 = {gs.best_score_:.4f}")
        print(f"   best params: "
              f"{ {k.split('__')[-1]: v for k, v in gs.best_params_.items()} }")

    # ---- Fit every model on the training set and score on the test set ----
    print("\n" + "=" * 70)
    print("TEST SET RESULTS (unseen data, price in lakhs INR)")
    print("=" * 70)
    fitted = {}
    for name, reg in candidates.items():
        fitted[name] = make_pipeline(reg).fit(X_train, y_train)
    fitted.update(tuned)

    results = pd.DataFrame(rows)
    test_metrics = {n: evaluate(m, X_test, y_test) for n, m in fitted.items()}
    for col in ["R2", "MAE", "RMSE"]:
        results[f"Test_{col}"] = results["Model"].map(
            {n: m[col] for n, m in test_metrics.items()})
    results = results.sort_values("CV_R2_mean", ascending=False)
    print(results.round(4).to_string(index=False))
    results.round(4).to_csv(ROOT / "model_comparison.csv", index=False)

    # Best model is chosen using CROSS-VALIDATION only (not the test set)
    best_name = results.iloc[0]["Model"]
    best = fitted[best_name]
    m = test_metrics[best_name]
    print(f"\nBest model (by CV): {best_name}")
    print(f"  Test R2   : {m['R2']:.4f}")
    print(f"  Test MAE  : {m['MAE']:.3f} lakhs  (~Rs {m['MAE'] * 1e5:,.0f})")
    print(f"  Test RMSE : {m['RMSE']:.3f} lakhs")

    # ---- Plots ----
    plot_df = results[results["Model"] != "Baseline (mean)"]
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=plot_df, x="CV_R2_mean", y="Model", hue="Model",
                palette="viridis", legend=False)
    plt.xlim(0.7, 1.0)
    plt.title("Cross-Validated R2 by Model")
    plt.xlabel("Mean CV R2")
    plt.tight_layout()
    plt.savefig(ROOT / "04_model_comparison.png", dpi=150)
    plt.close()

    pred = best.predict(X_test)
    feats_test = add_features(X_test)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(x=y_test, y=pred, hue=feats_test["Vehicle_Type"],
                    ax=axes[0], alpha=0.8)
    lim = [0, max(y_test.max(), pred.max()) * 1.05]
    axes[0].plot(lim, lim, "r--", label="Perfect prediction")
    axes[0].set(xlabel="Actual price (lakhs)",
                ylabel="Predicted price (lakhs)",
                title=f"Actual vs Predicted - {best_name}")
    axes[0].legend()
    sns.histplot(y_test - pred, bins=20, kde=True, ax=axes[1], color="coral")
    axes[1].axvline(0, color="k", ls="--")
    axes[1].set(xlabel="Residual (actual - predicted, lakhs)",
                title="Residual Distribution")
    plt.tight_layout()
    plt.savefig(ROOT / "05_actual_vs_predicted.png", dpi=150)
    plt.close()

    # Permutation importance on RAW input columns (model-agnostic)
    imp = permutation_importance(best, X_test, y_test, n_repeats=20,
                                 random_state=RANDOM_STATE, scoring="r2")
    imp_s = pd.Series(imp.importances_mean, index=RAW_COLUMNS).sort_values()
    plt.figure(figsize=(7, 4.5))
    imp_s.plot.barh(color="teal")
    plt.title("Permutation Feature Importance (drop in R2 when shuffled)")
    plt.tight_layout()
    plt.savefig(ROOT / "06_feature_importance.png", dpi=150)
    plt.close()
    print("\nFeature importance (drop in test R2 when shuffled):")
    print(imp_s.sort_values(ascending=False).round(4).to_string())

    # ---- Save ----
    joblib.dump(best, ROOT / "car_price_model.joblib")
    print(f"\nSaved model -> {ROOT / 'car_price_model.joblib'}")


if __name__ == "__main__":
    main()
