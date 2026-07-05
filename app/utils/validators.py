"""
Input Validation
--------------------
Purpose: verify that incoming request data is complete, correctly typed,
and within plausible ranges BEFORE it reaches the preprocessing/model
pipeline.

WHY THIS MATTERS -- specifically for THIS model:
    Our encoders were fit on a fixed vocabulary during training (e.g.
    LabelEncoder for 'sex' only knows 'F' and 'M'). If a user submits
    'Female' instead of 'F', the encoder will raise an unhandled
    exception deep inside preprocessing -- a confusing 500 error with a
    cryptic sklearn traceback, not a helpful message. Validating input
    HERE, with clear error messages, means bad requests are rejected
    immediately and helpfully, before they can cause a confusing crash
    further down the pipeline.
"""

# Every field the model needs, and the categories each categorical field
# is allowed to take -- taken directly from the dataset's own
# documentation (Phase 2/3), not guessed.
ALLOWED_CATEGORIES = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["yes", "no"],
    "famsup": ["yes", "no"],
    "paid": ["yes", "no"],
    "activities": ["yes", "no"],
    "nursery": ["yes", "no"],
    "higher": ["yes", "no"],
    "internet": ["yes", "no"],
    "romantic": ["yes", "no"],
}

# Numeric fields and their plausible (min, max) ranges, based on the
# dataset's own documentation and observed values (Phase 2's
# describe() output).
NUMERIC_RANGES = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 100),
}

REQUIRED_FIELDS = list(ALLOWED_CATEGORIES.keys()) + list(NUMERIC_RANGES.keys())


def validate_student_input(data: dict) -> list:
    """
    Validate a raw input dictionary against required fields, allowed
    categories, and numeric ranges.

    Returns a list of human-readable error strings. An empty list means
    the input is valid. We deliberately collect ALL errors and return
    them together, rather than stopping at the first one -- so a user
    fixing their request can see every problem at once, instead of
    fixing one field, resubmitting, and discovering the next error.
    """
    errors = []

    # --- Check for missing fields ---
    missing_fields = [field for field in REQUIRED_FIELDS if field not in data]
    if missing_fields:
        errors.append(f"Missing required fields: {', '.join(missing_fields)}")
        # If fields are missing, skip further checks on those fields --
        # there's nothing useful to validate about a value that isn't there.

    # --- Check categorical fields ---
    for field, allowed_values in ALLOWED_CATEGORIES.items():
        if field not in data:
            continue
        value = data[field]
        if value not in allowed_values:
            errors.append(
                f"Invalid value for '{field}': got '{value}', "
                f"expected one of {allowed_values}"
            )

    # --- Check numeric fields ---
    for field, (min_val, max_val) in NUMERIC_RANGES.items():
        if field not in data:
            continue
        value = data[field]

        # Type check first -- a string like "abc" must be caught before
        # attempting a numeric range comparison, which would raise a
        # TypeError otherwise.
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"Field '{field}' must be a number, got: {value!r}")
            continue

        if not min_val <= value <= max_val:
            errors.append(
                f"Field '{field}' must be between {min_val} and {max_val}, got: {value}"
            )

    return errors
