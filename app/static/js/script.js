/**
 * Student Performance Prediction -- Frontend Logic
 * ---------------------------------------------------
 * Responsibilities, kept deliberately separate:
 *   1. Keep range slider <output> labels in sync as the user drags them
 *   2. Collect form data and convert it to the JSON shape the backend expects
 *   3. Call POST /predict, handle loading/success/error states
 *   4. Translate a numeric grade into a human "Performance Level" + color
 *
 * No framework is used here on purpose -- for a form this size, vanilla
 * JS keeps the page fast and dependency-free, and every line is easy to
 * explain in an interview without referencing library internals.
 */

document.addEventListener("DOMContentLoaded", () => {
    initRangeOutputs();
    initFormSubmit();
});

/**
 * Every <input type="range"> has a paired <output> tag showing its
 * current numeric value. Browsers don't do this automatically -- we
 * update the output's text every time the slider fires an "input" event.
 */
function initRangeOutputs() {
    const rangeFields = ["famrel", "freetime", "goout", "Dalc", "Walc", "health"];

    rangeFields.forEach((fieldId) => {
        const input = document.getElementById(fieldId);
        const output = document.getElementById(`${fieldId}-out`);
        if (!input || !output) return;

        input.addEventListener("input", () => {
            output.textContent = input.value;
        });
    });
}

function initFormSubmit() {
    const form = document.getElementById("prediction-form");
    form.addEventListener("submit", handleSubmit);
}

async function handleSubmit(event) {
    event.preventDefault();

    const form = event.target;
    const errorBox = document.getElementById("form-errors");
    const submitButton = document.getElementById("predict-btn");

    clearErrors(errorBox);
    setLoadingState(submitButton, true);

    try {
        const payload = collectFormData(form);
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });

        const body = await response.json();

        if (!response.ok) {
            // The backend (Phase 7) always returns { error, details? }
            // on 4xx/5xx responses -- we surface that directly rather
            // than inventing our own generic message, so the user sees
            // exactly what the server told us.
            showErrors(errorBox, body);
            return;
        }

        renderStamp(body.predicted_grade, body.model_used);
    } catch (networkError) {
        // fetch() itself throws only for network-level failures (server
        // unreachable, CORS, etc.) -- distinct from the try block above,
        // which handles the server responding WITH an error status.
        showErrors(errorBox, {
            error: "Could not reach the server. Check your connection and try again.",
        });
    } finally {
        setLoadingState(submitButton, false);
    }
}

/**
 * Reads every field in the form and builds the exact JSON shape
 * app/utils/validators.py expects: numeric fields as numbers (not
 * strings -- HTML form values are always strings by default), every
 * other field as-is.
 */
function collectFormData(form) {
    const numericFields = new Set([
        "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
        "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
    ]);

    const formData = new FormData(form);
    const payload = {};

    for (const [key, value] of formData.entries()) {
        payload[key] = numericFields.has(key) ? Number(value) : value;
    }

    return payload;
}

function setLoadingState(button, isLoading) {
    const label = button.querySelector(".predict-btn__label");
    const spinner = button.querySelector(".predict-btn__spinner");

    button.disabled = isLoading;
    spinner.hidden = !isLoading;
    label.textContent = isLoading ? "Predicting…" : "Predict Final Grade";
}

function clearErrors(errorBox) {
    errorBox.hidden = true;
    errorBox.innerHTML = "";
}

function showErrors(errorBox, body) {
    errorBox.hidden = false;

    let html = `<strong>${escapeHtml(body.error || "Something went wrong")}</strong>`;
    if (Array.isArray(body.details) && body.details.length > 0) {
        html += "<ul>" + body.details.map((d) => `<li>${escapeHtml(d)}</li>`).join("") + "</ul>";
    }
    errorBox.innerHTML = html;
}

/**
 * Maps a predicted grade (0-20 scale, matching the Portuguese grading
 * system this dataset uses) to a human-readable performance level and
 * an accent color. Thresholds are a simple, defensible split of the
 * 0-20 range -- not derived from the model itself, just a readable
 * label layered on top of a raw number for a non-technical viewer.
 */
function getPerformanceLevel(grade) {
    if (grade >= 16) return { label: "EXCELLENT", colorVar: "--chalk-green" };
    if (grade >= 12) return { label: "GOOD", colorVar: "--chalk-green" };
    if (grade >= 8)  return { label: "AVERAGE", colorVar: "--brass-gold" };
    return { label: "AT RISK", colorVar: "--grade-red" };
}

function renderStamp(grade, modelName) {
    const placeholder = document.getElementById("result-placeholder");
    const stamp = document.getElementById("stamp");
    const gradeEl = document.getElementById("stamp-grade");
    const verdictEl = document.getElementById("stamp-verdict");
    const modelEl = document.getElementById("stamp-model");

    const level = getPerformanceLevel(grade);

    gradeEl.textContent = grade.toFixed(1);
    verdictEl.textContent = level.label;
    modelEl.textContent = `Predicted by ${modelName}`;

    stamp.style.setProperty("--stamp-color", `var(${level.colorVar})`);

    placeholder.hidden = true;
    stamp.hidden = false;

    // Restart the "thunk" animation even if a previous prediction
    // already played it -- removing and re-adding the element via a
    // reflow trick (toggling 'hidden' already forces this in most
    // browsers, but re-triggering explicitly keeps it reliable).
    stamp.style.animation = "none";
    // eslint-disable-next-line no-unused-expressions
    stamp.offsetHeight; // force reflow
    stamp.style.animation = "";
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}
