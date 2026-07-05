"""
Model Training & Comparison
------------------------------
Trains four regression algorithms on the same preprocessed data and
compares their performance using consistent metrics.

Design choice: we deliberately exclude G1 and G2 (see Phase 3 EDA --
they correlate at ~0.80/~0.90 with G3, which would make this a data
leakage problem rather than a genuine prediction problem). This is
controlled by a single flag in preprocess.py, so it can be reverted
easily if needed.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from src.data_processing.preprocess import build_preprocessing_pipeline
from src.ml.evaluate import evaluate_predictions
from src.utils.config import RANDOM_STATE


def get_model_candidates() -> dict:
    """
    Define every model we want to compare, in one place.

    random_state is set wherever the algorithm has any internal
    randomness (Decision Tree's feature/split tie-breaking, Random
    Forest's bootstrapping, Gradient Boosting's subsampling) -- this
    ensures our comparison results are reproducible, not lucky.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=5, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=6, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }


def train_and_compare_models(include_leaky_grades: bool = False) -> pd.DataFrame:
    """
    Train every candidate model on the same train/test split and return
    a comparison table of their test-set performance.

    Note: X_train/X_test are scaled (StandardScaler) by the
    preprocessing pipeline. Linear Regression genuinely needs this;
    the tree-based models don't strictly need it, but scaling doesn't
    hurt them either (splits are based on relative order, which scaling
    preserves) -- so using one consistent dataset for all four models
    keeps the comparison fair and the code simple.
    """
    X_train, X_test, y_train, y_test, artifacts = build_preprocessing_pipeline(
        include_leaky_grades=include_leaky_grades, scale_features=True
    )

    models = get_model_candidates()
    results = []
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = evaluate_predictions(y_test, predictions)
        metrics["Model"] = name
        results.append(metrics)
        fitted_models[name] = model

    comparison_df = pd.DataFrame(results)[["Model", "MAE", "MSE", "RMSE", "R2"]]
    comparison_df = comparison_df.sort_values(
        "R2", ascending=False
    ).reset_index(drop=True)

    return comparison_df, fitted_models, (X_train, X_test, y_train, y_test), artifacts


if __name__ == "__main__":
    comparison_df, fitted_models, split_data, artifacts = train_and_compare_models(
        include_leaky_grades=False
    )
    print(comparison_df.to_string(index=False))
