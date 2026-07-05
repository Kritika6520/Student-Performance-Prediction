"""
Centralized configuration for the Student Performance Prediction project.

Why this file exists:
    Hardcoding file paths and column names directly inside preprocessing/
    training scripts means that if a path or column list needs to change,
    you have to hunt through multiple files. Centralizing these constants
    means one change, one place -- reducing bugs and making the codebase
    easier to maintain (a genuine software engineering best practice, not
    just an ML one).
"""

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
RAW_DATA_PATH = "data/raw/student-mat.csv"
PROCESSED_DATA_DIR = "data/processed"
MODEL_DIR = "models"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------------------------------------------------------------------------
# Target variable
# ---------------------------------------------------------------------------
TARGET_COLUMN = "G3"

# Grades from earlier periods -- excluded or included depending on the
# modeling strategy decided in Phase 5 (they are extremely correlated
# with G3, as shown by EDA in Phase 3: G1 ~0.80, G2 ~0.90 correlation).
LEAKY_GRADE_COLUMNS = ["G1", "G2"]

# ---------------------------------------------------------------------------
# Column groupings for encoding
# ---------------------------------------------------------------------------
# Binary categorical columns (exactly 2 categories) -> Label Encoding is
# safe here because there's no risk of implying a false ordinal
# relationship between just two categories.
BINARY_CATEGORICAL_COLUMNS = [
    "school",      # GP / MS
    "sex",         # F / M
    "address",     # U / R
    "famsize",     # LE3 / GT3
    "Pstatus",     # A / T
    "schoolsup",   # yes / no
    "famsup",      # yes / no
    "paid",        # yes / no
    "activities",  # yes / no
    "nursery",     # yes / no
    "higher",      # yes / no
    "internet",    # yes / no
    "romantic",    # yes / no
]

# Nominal categorical columns (3+ categories, no natural order) ->
# One-Hot Encoding is required to avoid implying a false ranking.
NOMINAL_CATEGORICAL_COLUMNS = [
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
]

# Numeric columns that are already suitable for direct use, but may
# benefit from scaling depending on the chosen algorithm.
NUMERIC_COLUMNS = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
