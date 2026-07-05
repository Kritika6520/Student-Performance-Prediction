"""
Model Evaluation Utilities
-----------------------------
Regression metrics -- separate from training logic because "how good is
this model" is a distinct responsibility from "how do I build this model."
Keeping this separate means we can reuse these exact metric functions
regardless of which algorithm produced the predictions.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(y_true, y_pred) -> dict:
    """
    Compute the three standard regression metrics for this project.

    WHY THESE FOUR METRICS, AND WHAT EACH ONE ACTUALLY TELLS US:

    MAE (Mean Absolute Error):
        Average absolute difference between predicted and actual G3.
        Easiest to explain to a non-technical audience: "on average,
        our prediction is off by X grade points." Treats all errors
        linearly -- a 4-point error is exactly twice as bad as a
        2-point error.

    MSE (Mean Squared Error):
        Average of the SQUARED differences between predicted and
        actual G3. Squaring punishes large errors much more heavily
        than small ones (an error of 4 contributes 16, not 4, to the
        average). Its unit is "grade points squared," which is why
        it's harder to interpret on its own -- it exists mainly as the
        direct input to RMSE below, and because some optimization
        algorithms use it internally as a loss function.

    RMSE (Root Mean Squared Error):
        The square root of MSE, which brings the units back to
        "grade points" (the same units as MAE), while still keeping
        MSE's property of penalizing large errors more heavily. If
        RMSE is noticeably higher than MAE for a given model, that gap
        itself is informative -- it signals that a few predictions are
        WAY off, rather than errors being uniformly moderate.

    R² (Coefficient of Determination):
        The proportion of variance in G3 that the model explains,
        scaled so that 1.0 = perfect prediction, 0.0 = no better than
        always predicting the mean, and negative values mean WORSE than
        just guessing the mean every time. This is the metric most
        commonly quoted when comparing regression models.
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
