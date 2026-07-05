# Student Performance Prediction System

A full-stack machine learning web application that predicts a student's final
grade (0–20 scale) from academic, family, and lifestyle attributes — **without
relying on prior exam scores** — using the UCI Student Performance dataset
(Mathematics course).

Built end-to-end: data exploration → feature engineering → model comparison →
Flask API → responsive frontend → deployment.

---

## Live Demo

_[Add your deployed Render URL here once live, e.g. `https://student-performance-prediction.onrender.com`]_

---

## Why This Project Is Interesting (Not Just "Another Grade Predictor")

Most tutorials using this dataset include `G1` and `G2` (first- and
second-period grades) as features. We deliberately **excluded** them:

- `G1`/`G2` correlate with the final grade `G3` at **0.80 / 0.90** — including
  them means the model is mostly interpolating between grades a school
  already has on record, not genuinely predicting anything.
- Excluding them creates a harder, but far more useful, problem: predicting
  risk **before** any interim grades exist, from behavioral and background
  data alone.
- This is reflected honestly in the results: our best model (Random Forest)
  achieves an R² of ~0.26 on this harder version of the problem — a modest
  but honest number, backed by a full before/after comparison (R² jumps to
  ~0.81 the moment G1/G2 are added back in, proving the leakage effect
  concretely rather than just asserting it).

## Tech Stack

| Layer | Tools |
|---|---|
| Data & ML | Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib |
| Backend | Flask (app factory pattern, Blueprints) |
| Frontend | HTML, CSS, vanilla JavaScript (no framework) |
| Deployment | Gunicorn (production WSGI server), Render |

## Project Structure

```
student-performance-prediction/
├── data/raw/student-mat.csv          # Original UCI dataset (untouched)
├── notebooks/                          # EDA, training, and integration test scripts
│   ├── 01_dataset_understanding.py
│   ├── 02_eda_script.py
│   ├── 03_model_evaluation_and_save.py
│   ├── 04_integration_tests.py
│   └── figures/                          # Saved EDA plots
├── src/
│   ├── data_processing/preprocess.py    # Encoding, scaling, train/test split
│   ├── ml/
│   │   ├── train.py                      # Trains & compares 4 regression models
│   │   └── evaluate.py                   # MAE / MSE / RMSE / R² metrics
│   └── utils/config.py                    # Central ML pipeline constants
├── models/student_performance_model.joblib # Trained model + encoders + scaler
├── app/                                     # Flask web application
│   ├── __init__.py                           # App factory + error handlers
│   ├── config.py                             # Web-layer config
│   ├── routes.py                             # /  and  /predict routes
│   ├── utils/
│   │   ├── model_loader.py                     # Cached model loading
│   │   ├── validators.py                       # Input validation rules
│   │   └── preprocessing.py                    # Raw input -> model-ready features
│   ├── templates/index.html                   # Student information form + result stamp
│   └── static/{css,js}/                        # Styling and frontend logic
├── wsgi.py                                    # Production/dev entry point
├── Procfile                                    # Render/Heroku start command
├── requirements.txt
└── .gitignore
```

## How the Pipeline Fits Together

```
raw CSV ──> EDA ──> preprocess.py (encode + scale) ──> train.py (4 models compared)
   ──> evaluate.py (MAE/MSE/RMSE/R²) ──> best model + encoders + scaler saved via Joblib
   ──> Flask loads bundle once at startup ──> /predict validates + transforms + predicts
   ──> JSON response ──> frontend renders a color-coded "grade stamp"
```

## Model Performance (Test Set)

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| **Random Forest (selected)** | 3.10 | 15.18 | 3.90 | **0.26** |
| Gradient Boosting | 3.22 | 16.06 | 4.01 | 0.22 |
| Linear Regression | 3.40 | 17.60 | 4.20 | 0.14 |
| Decision Tree | 3.42 | 20.04 | 4.48 | 0.02 |

Top predictive features (Random Forest importances): `absences`, `failures` —
together accounting for ~43% of the model's decisions. Full reasoning and
plots are in `notebooks/02_eda_script.py` and its saved figures.

## API Reference

### `POST /predict`

Request body (JSON) — every field is required:

```json
{
  "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "LE3", "Pstatus": "T",
  "Medu": 2, "Fedu": 2, "Mjob": "at_home", "Fjob": "other", "guardian": "mother", "reason": "course",
  "traveltime": 2, "studytime": 2, "failures": 0, "absences": 4,
  "schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "yes",
  "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
  "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 4
}
```

Success response (`200`):
```json
{ "predicted_grade": 10.91, "model_used": "Random Forest" }
```

Error response (`400`):
```json
{ "error": "Invalid input", "details": ["Field 'age' must be between 15 and 22, got: 150"] }
```

Full list of allowed categorical values and numeric ranges: `app/utils/validators.py`.

## Running Locally

```bash
git clone <your-repo-url>
cd student-performance-prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

python wsgi.py
# App runs at http://127.0.0.1:5000
```

## Retraining the Model

```bash
python -m src.ml.train                          # Train & compare all 4 models
python notebooks/03_model_evaluation_and_save.py  # Evaluate, select best, save via Joblib
```

This regenerates `models/student_performance_model.joblib`. Commit the updated
file if you retrain — see the note in `.gitignore` for why this file is
intentionally tracked in version control.

## Deployment (Render)

See the step-by-step guide below. In short:

1. Push this repo to GitHub (including `models/student_performance_model.joblib`).
2. Create a new **Web Service** on [Render](https://render.com), connected to your repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn wsgi:app` (already defined in `Procfile`)
5. Deploy, then visit the assigned `.onrender.com` URL.

## Known Limitations (Worth Stating Honestly)

- **Small dataset** (395 students) — results should be read as illustrative,
  not as a validated tool for real school deployment.
- **R² of 0.26** means the model explains roughly a quarter of grade
  variance from behavioral/demographic data alone — most of what determines
  a final grade genuinely isn't captured by this feature set, and that's
  an honest, expected result given the difficulty of the problem, not a bug.
- **Grade-0 cluster**: a subset of students scored exactly 0, likely
  representing dropouts/no-shows rather than poor exam performance — the
  model cannot distinguish these cases from genuine low performance.
- **School imbalance**: 349 students from one school (`GP`) vs 46 from the
  other (`MS`) — conclusions about the smaller school should be treated
  cautiously.

## License

This project uses the UCI Student Performance dataset (Cortez & Silva, 2008)
for educational purposes.
