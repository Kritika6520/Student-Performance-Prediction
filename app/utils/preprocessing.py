"""
Inference-Time Preprocessing
----------------------------------
Purpose: transform a single raw student record (as submitted by a real
user) into the exact numeric feature vector format the trained model
expects.

WHY THIS MUST MIRROR TRAINING EXACTLY:
    This is the failure mode flagged all the way back in Phase 1's
    workflow diagram: if training data was label-encoded, one-hot
    encoded, and scaled, but a new prediction request is fed to the
    model as raw, untransformed text, the model will either crash or
    silently produce a meaningless prediction. The fix is to reuse the
    SAME fitted encoder/scaler objects saved in the Phase 6 Joblib
    bundle -- not create new ones -- so a value like 'F' is guaranteed
    to map to the same number it mapped to during training.
"""

import pandas as pd


def transform_raw_input(data: dict, model_bundle: dict) -> pd.DataFrame:
    """
    Convert a raw input dictionary into a single-row DataFrame matching
    the exact column structure the model was trained on.

    Steps (deliberately mirroring src/data_processing/preprocess.py):
        1. Build a single-row DataFrame from the raw input
        2. Apply the SAVED LabelEncoders to binary categorical columns
        3. Apply the SAVED OneHotEncoder to nominal categorical columns
        4. Reindex columns to match the exact training-time column order
        5. Apply the SAVED StandardScaler to numeric columns

    Raises ValueError with a clear message if a category is
    encountered that the encoder never saw during training (this
    should already be prevented by validators.py, but we defend
    against it here too -- never trust that upstream validation is the
    only line of defense).
    """
    df = pd.DataFrame([data])

    label_encoders = model_bundle["label_encoders"]
    onehot_encoder = model_bundle["onehot_encoder"]
    scaler = model_bundle["scaler"]
    feature_columns = model_bundle["feature_columns"]
    binary_columns = model_bundle["binary_categorical_columns"]
    nominal_columns = model_bundle["nominal_categorical_columns"]
    numeric_columns = model_bundle["numeric_columns"]

    # --- Step 2: Label-encode binary categorical columns ---
    for col in binary_columns:
        encoder = label_encoders[col]
        try:
            df[col] = encoder.transform(df[col])
        except ValueError as exc:
            raise ValueError(
                f"Unrecognized category for '{col}': {df[col].iloc[0]!r}"
            ) from exc

    # --- Step 3: One-Hot encode nominal categorical columns ---
    encoded_array = onehot_encoder.transform(df[nominal_columns])
    encoded_df = pd.DataFrame(
        encoded_array,
        columns=onehot_encoder.get_feature_names_out(nominal_columns),
        index=df.index,
    )
    df = df.drop(columns=nominal_columns)
    df = pd.concat([df, encoded_df], axis=1)

    # --- Step 4: Align column order exactly with training-time columns ---
    # Any column the model expects but that's missing here would become
    # NaN; reindex with fill_value=0 guards against that (it shouldn't
    # happen if validators.py did its job, but this keeps the function
    # safe even if called from somewhere without that validation).
    df = df.reindex(columns=feature_columns, fill_value=0)

    # --- Step 5: Scale numeric columns using the SAVED (already-fitted) scaler ---
    if scaler is not None:
        df[numeric_columns] = scaler.transform(df[numeric_columns])

    return df
