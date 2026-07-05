"""
Phase 6: Model Evaluation & Final Model Selection
-----------------------------------------------------
Purpose:
    1. Evaluate all four trained models using MAE, MSE, RMSE, and R^2
    2. Investigate WHY the winning model performs better (feature
       importance, not just a leaderboard number)
    3. Select and justify a final model
    4. Persist the final model AND its preprocessing artifacts to disk
       using Joblib, ready for the Flask app in Phase 7
"""

import os
import joblib
import pandas as pd

from src.ml.train import train_and_compare_models

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "student_performance_model.joblib")


def main():
    # -----------------------------------------------------------------
    # STEP 1: Train all models and get the comparison table
    # -----------------------------------------------------------------
    comparison_df, fitted_models, split_data, artifacts = train_and_compare_models(
        include_leaky_grades=False
    )
    X_train, X_test, y_train, y_test = split_data

    print("=" * 70)
    print("MODEL COMPARISON TABLE (sorted by R^2, best first)")
    print("=" * 70)
    print(comparison_df.to_string(index=False))

    # -----------------------------------------------------------------
    # STEP 2: Identify the best model by R^2
    # -----------------------------------------------------------------
    best_model_name = comparison_df.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]

    print("\n" + "=" * 70)
    print(f"SELECTED MODEL: {best_model_name}")
    print("=" * 70)

    # -----------------------------------------------------------------
    # STEP 3: Explain WHY it performs better -- feature importance
    # -----------------------------------------------------------------
    # Only tree-based models expose feature_importances_. This tells us
    # which features the model relied on most when making splits --
    # a direct, concrete answer to "why does this model perform better,"
    # rather than a vague appeal to "it's more powerful."
    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": X_train.columns,
            "importance": best_model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        print("\nTop 10 most influential features:")
        print(importance_df.head(10).to_string(index=False))
    else:
        importance_df = None

    # -----------------------------------------------------------------
    # STEP 4: Save the final model + all preprocessing artifacts
    # -----------------------------------------------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "label_encoders": artifacts["label_encoders"],
        "onehot_encoder": artifacts["onehot_encoder"],
        "scaler": artifacts["scaler"],
        "feature_columns": artifacts["feature_columns"],
        "include_leaky_grades": artifacts["include_leaky_grades"],
        "binary_categorical_columns": artifacts["binary_categorical_columns"],
        "nominal_categorical_columns": artifacts["nominal_categorical_columns"],
        "numeric_columns": artifacts["numeric_columns"],
        "test_set_metrics": comparison_df.iloc[0].to_dict(),
    }

    joblib.dump(model_bundle, MODEL_PATH)
    print(f"\nModel bundle saved to: {MODEL_PATH}")

    return comparison_df, best_model_name, importance_df


if __name__ == "__main__":
    main()
