"""
Feature Engineering / Preprocessing Module
--------------------------------------------
This module converts the raw student-mat.csv DataFrame into a fully
numeric, model-ready format.

Design principle: every function does ONE job (load, encode, scale, split)
and returns data -- nothing is printed or hidden inside a giant script.
This makes each step independently testable and reusable from train.py,
evaluate.py, or the Flask app's prediction pipeline (Phase 6), without
duplicating logic.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from src.utils.config import (
    RAW_DATA_PATH,
    TARGET_COLUMN,
    LEAKY_GRADE_COLUMNS,
    BINARY_CATEGORICAL_COLUMNS,
    NOMINAL_CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    RANDOM_STATE,
    TEST_SIZE,
)


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw student performance dataset.

    The file is semicolon-separated (UCI's original format), not
    comma-separated -- see Phase 2 for why this matters.
    """
    return pd.read_csv(path, sep=";")


def drop_leaky_grades(df: pd.DataFrame, include_leaky_grades: bool) -> pd.DataFrame:
    """
    Optionally remove G1 and G2 from the feature set.

    Why this function exists (recap from Phase 3 EDA):
        G1 and G2 correlate at ~0.80 and ~0.90 with G3 respectively.
        Including them produces a highly accurate but less genuinely
        useful model (it mostly interpolates between known grades).
        Excluding them creates a harder, but more practically valuable,
        early-warning prediction problem.

    We keep this as a single toggle so both versions of the model can be
    trained from the exact same pipeline, with no duplicated code.
    """
    if include_leaky_grades:
        return df
    return df.drop(columns=LEAKY_GRADE_COLUMNS)


def encode_binary_columns(df: pd.DataFrame, columns: list):
    """
    Label-encode binary (2-category) categorical columns.

    WHY LABEL ENCODING IS SAFE HERE:
        With exactly two categories, encoding them as 0 and 1 cannot
        imply a false "greater than" relationship the way it would for
        3+ unordered categories -- there is no third value to be
        misordered against.

    NOTE ON FITTING STRATEGY:
        LabelEncoder here is fit on the FULL column (not just the
        training split). This is intentional and NOT the same kind of
        leakage as scaling: encoding just maps a fixed, known vocabulary
        ('yes'/'no', 'M'/'F') to numbers -- it doesn't learn any
        statistical property (mean, variance) that depends on the
        target's distribution. Fitting it on the full data only
        prevents an "unseen label" crash if a category happened to be
        absent from the training split by chance.

    Returns the transformed DataFrame AND a dict of {column: fitted
    encoder}. We must keep these fitted encoders -- if a real user later
    submits "F" for sex, the Flask app needs the SAME encoder that
    learned "F" -> 0 during training, not a freshly created one that
    might assign the opposite mapping.
    """
    df = df.copy()
    fitted_encoders = {}
    for col in columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        fitted_encoders[col] = encoder
    return df, fitted_encoders


def encode_nominal_columns(df: pd.DataFrame, columns: list):
    """
    One-Hot encode nominal (3+ category, unordered) categorical columns.

    WHY ONE-HOT ENCODING IS REQUIRED HERE:
        Columns like 'Mjob' (mother's job) have categories such as
        'teacher', 'health', 'services', 'at_home', 'other' -- there is
        no meaningful numeric order between these. Label Encoding would
        force a false ranking (e.g. implying 'teacher' > 'at_home').

    drop='first' avoids the "dummy variable trap": for a column with k
    categories, only k-1 binary columns are needed, since the last
    category is fully implied when all others are 0. Keeping all k
    columns creates redundant, perfectly correlated information that
    can destabilize linear models.

    Returns the transformed DataFrame AND the fitted OneHotEncoder, for
    the same reuse-at-inference-time reason as encode_binary_columns.
    """
    encoder = OneHotEncoder(drop="first", sparse_output=False)
    encoded_array = encoder.fit_transform(df[columns])

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(columns),
        index=df.index,
    )

    df = df.drop(columns=columns)
    df = pd.concat([df, encoded_df], axis=1)
    return df, encoder


def split_features_target(df: pd.DataFrame, target_column: str = TARGET_COLUMN):
    """Separate the DataFrame into feature matrix X and target vector y."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series):
    """
    Split data into training and test sets.

    test_size=0.2 (from config): with 395 rows total, this leaves
    roughly 316 training rows and 79 test rows -- enough for the model
    to learn from, while keeping a reasonably sized held-out set for a
    trustworthy performance estimate.

    random_state ensures the SAME split every time this code runs, so
    results are reproducible and comparable across experiments.
    """
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


# pylint: disable=invalid-name
# X_train/X_test follow scikit-learn's own X/y naming convention --
# see the note in build_preprocessing_pipeline() for the full rationale.
def scale_numeric_features(X_train: pd.DataFrame, X_test: pd.DataFrame, columns: list):
    """
    Standardize numeric columns to mean 0, standard deviation 1.

    CRITICAL ORDERING RULE:
        The scaler is fit ONLY on X_train, then used to transform both
        X_train and X_test. If we fit it on the combined dataset (or on
        X_test), statistics from the test set (its mean/std) would
        leak into how the training data gets represented -- a subtle
        form of data leakage that inflates evaluation performance
        optimistically. This is why train/test split must happen BEFORE
        any fitting step that learns statistics from the data.
    """
    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    X_train[columns] = scaler.fit_transform(X_train[columns])
    X_test[columns] = scaler.transform(X_test[columns])

    return X_train, X_test, scaler


def build_preprocessing_pipeline(include_leaky_grades: bool = True, scale_features: bool = True):
    """
    Full, end-to-end preprocessing pipeline, orchestrating every step
    above in the correct order:

        1. Load raw data
        2. Optionally drop G1/G2 (leaky grade columns)
        3. Encode binary categorical columns (Label Encoding)
        4. Encode nominal categorical columns (One-Hot Encoding)
        5. Split into features (X) and target (y)
        6. Split into train/test sets
        7. Scale numeric features (fit on train only) -- optional,
           since tree-based models don't require it

    Returns X_train, X_test, y_train, y_test, and an `artifacts` dict
    containing every fitted object (label encoders, one-hot encoder,
    scaler, final feature column order) needed to transform brand-new,
    raw user input EXACTLY the way training data was transformed. This
    `artifacts` dict is what we save with Joblib in Phase 6 -- saving
    the model alone is not enough for real deployment.
    """
    df = load_raw_data()
    df = drop_leaky_grades(df, include_leaky_grades)
    df, label_encoders = encode_binary_columns(df, BINARY_CATEGORICAL_COLUMNS)
    df, onehot_encoder = encode_nominal_columns(df, NOMINAL_CATEGORICAL_COLUMNS)

    # pylint: disable=invalid-name
    # X_train/X_test/y_train/y_test intentionally follow scikit-learn's
    # own X (feature matrix) / y (target vector) convention rather than
    # PEP8 snake_case -- this is the standard, more readable naming for
    # anyone with ML experience reading this code, and matches every
    # scikit-learn tutorial and the library's own documentation.
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    scaler = None
    if scale_features:
        X_train, X_test, scaler = scale_numeric_features(X_train, X_test, NUMERIC_COLUMNS)

    artifacts = {
        "label_encoders": label_encoders,
        "onehot_encoder": onehot_encoder,
        "scaler": scaler,
        "feature_columns": list(X_train.columns),
        "include_leaky_grades": include_leaky_grades,
        "binary_categorical_columns": BINARY_CATEGORICAL_COLUMNS,
        "nominal_categorical_columns": NOMINAL_CATEGORICAL_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
    }

    return X_train, X_test, y_train, y_test, artifacts
