"""
Phase 3: Exploratory Data Analysis (EDA)
------------------------------------------
Purpose: Visualize patterns in the data to build intuition BEFORE modeling.
Every plot here answers a specific question about the data, and every
answer informs a decision we'll make in preprocessing (Phase 4) or
modeling (Phase 5).

This script is written in Jupyter-notebook "cell" style (marked with # %%)
so it can be pasted directly into notebooks/eda.ipynb, one cell at a time.
"""

# %%
# ---------------------------------------------------------------------------
# CELL 1: Imports and setup
# ---------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Consistent visual style across all plots — makes the notebook look
# professional and cohesive rather than mismatched.
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# Load the dataset (same as Phase 2)
df = pd.read_csv("data/raw/student-mat.csv", sep=";")

FIG_DIR = "notebooks/figures"

# %%
# ---------------------------------------------------------------------------
# CELL 2: Grade Distribution (Target Variable — G3)
# ---------------------------------------------------------------------------
# WHAT: A histogram with a KDE (Kernel Density Estimate) curve overlaid,
#       showing how final grades (G3) are distributed across all students.
#
# WHY IT MATTERS: Before predicting a number, we must understand its shape.
#   - Is it roughly symmetric (normal-like) or skewed?
#   - Are there unusual spikes (e.g., many students scoring exactly 0)?
#   - This directly affects which evaluation metrics make sense later,
#     and whether the target might benefit from transformation.
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(df["G3"], bins=20, kde=True, color="steelblue", ax=ax)
ax.set_title("Distribution of Final Grades (G3)", fontsize=13, weight="bold")
ax.set_xlabel("Final Grade (G3)")
ax.set_ylabel("Number of Students")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/01_grade_distribution.png")
plt.close()

# %%
# ---------------------------------------------------------------------------
# CELL 3: Correlation Heatmap (Numeric Features)
# ---------------------------------------------------------------------------
# WHAT: A matrix showing the correlation coefficient (-1 to +1) between
#       every pair of numeric features. Darker/warmer colors = stronger
#       relationship.
#
# WHY IT MATTERS: This is the single most important plot in this phase.
#   - It reveals which features move together with G3 (our target).
#   - Critically, it quantifies the G1/G2/G3 relationship we flagged
#     back in Phase 1 — this is where we get the real numbers to make
#     that modeling decision.
numeric_df = df.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()

fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(
    corr_matrix,
    annot=True,        # print the actual correlation number in each cell
    fmt=".2f",          # round to 2 decimal places
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Correlation Heatmap — Numeric Features", fontsize=14, weight="bold")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/02_correlation_heatmap.png")
plt.close()

# Print the exact correlations with G3, sorted — we'll reference these
# numbers directly in our written analysis.
g3_correlations = corr_matrix["G3"].sort_values(ascending=False)
print("Correlation of every numeric feature with G3:")
print(g3_correlations)

# %%
# ---------------------------------------------------------------------------
# CELL 4: Boxplot — G3 by Weekly Study Time
# ---------------------------------------------------------------------------
# WHAT: A boxplot showing the spread (median, quartiles, outliers) of G3
#       for each studytime category (1=<2hrs, 2=2-5hrs, 3=5-10hrs, 4=>10hrs).
#
# WHY IT MATTERS: Correlation heatmaps only capture LINEAR relationships
#   between two numeric columns. A boxplot lets us see if a feature that
#   looks "ordinal" (1,2,3,4) actually has a meaningful, possibly non-linear,
#   relationship with the target — and reveals outliers within each group.
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="studytime", y="G3", hue="studytime", palette="Blues", legend=False, ax=ax)
ax.set_title("Final Grade (G3) by Weekly Study Time", fontsize=13, weight="bold")
ax.set_xlabel("Study Time Category (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)")
ax.set_ylabel("Final Grade (G3)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_boxplot_studytime.png")
plt.close()

# %%
# ---------------------------------------------------------------------------
# CELL 5: Boxplot — G3 by Number of Past Failures
# ---------------------------------------------------------------------------
# WHAT: Boxplot of G3 grouped by 'failures' (number of past class failures:
#       0, 1, 2, or 3+).
#
# WHY IT MATTERS: This tests a strong hypothesis — students who have failed
#   classes before are likely to score lower now. If this shows a clear,
#   strong downward trend, 'failures' becomes one of our most valuable
#   predictive features (and we'll confirm this against the heatmap number).
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="failures", y="G3", hue="failures", palette="Reds", legend=False, ax=ax)
ax.set_title("Final Grade (G3) by Number of Past Failures", fontsize=13, weight="bold")
ax.set_xlabel("Number of Past Class Failures")
ax.set_ylabel("Final Grade (G3)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/04_boxplot_failures.png")
plt.close()

# %%
# ---------------------------------------------------------------------------
# CELL 6: Histograms — Age and Absences
# ---------------------------------------------------------------------------
# WHAT: Two histograms side by side showing the distribution of student age
#       and number of absences.
#
# WHY IT MATTERS: 'absences' in particular is worth checking for outliers —
#   a student with, say, 75 absences in a semester is likely an extreme
#   case that could disproportionately affect a model if not handled
#   carefully. Age tells us how homogeneous the age group really is.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(df["age"], bins=8, kde=False, color="seagreen", ax=axes[0])
axes[0].set_title("Distribution of Student Age", weight="bold")
axes[0].set_xlabel("Age")

sns.histplot(df["absences"], bins=20, kde=False, color="darkorange", ax=axes[1])
axes[1].set_title("Distribution of Absences", weight="bold")
axes[1].set_xlabel("Number of Absences")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/05_histograms_age_absences.png")
plt.close()

# %%
# ---------------------------------------------------------------------------
# CELL 7: Count Plots — Key Categorical Features
# ---------------------------------------------------------------------------
# WHAT: Bar counts of categories for sex, school, address, and romantic
#       relationship status.
#
# WHY IT MATTERS: Before encoding categorical variables into numbers, we
#   need to see if any category is heavily imbalanced (e.g., 90% one value,
#   10% the other). Severe imbalance can make a feature less reliable, since
#   the model sees very few examples of the minority category.
fig, axes = plt.subplots(2, 2, figsize=(11, 9))

sns.countplot(data=df, x="sex", hue="sex", palette="Set2", legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Count by Sex", weight="bold")

sns.countplot(data=df, x="school", hue="school", palette="Set2", legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Count by School", weight="bold")

sns.countplot(data=df, x="address", hue="address", palette="Set2", legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Count by Address Type (Urban/Rural)", weight="bold")

sns.countplot(data=df, x="romantic", hue="romantic", palette="Set2", legend=False, ax=axes[1, 1])
axes[1, 1].set_title("Count by Romantic Relationship Status", weight="bold")

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/06_countplots_categorical.png")
plt.close()

# %%
# ---------------------------------------------------------------------------
# CELL 8: Pairplot — Grades and Key Numeric Features
# ---------------------------------------------------------------------------
# WHAT: A grid of scatter plots showing every pairwise relationship between
#       G1, G2, G3, absences, and studytime, with histograms on the diagonal.
#
# WHY IT MATTERS: This is the clearest possible visual proof of the G1/G2/G3
#   relationship — you'll SEE the near-perfectly diagonal scatter between
#   G1, G2, and G3, versus the much noisier relationship between absences/
#   studytime and G3. This single plot is often what an interviewer wants
#   you to describe when they ask "how did you decide whether to include
#   G1 and G2 as features?"
pairplot_cols = ["G1", "G2", "G3", "absences", "studytime"]
pairplot_fig = sns.pairplot(df[pairplot_cols], diag_kind="kde", corner=True)
pairplot_fig.fig.suptitle("Pairplot — Grades vs Absences vs Study Time", y=1.02, weight="bold")
pairplot_fig.savefig(f"{FIG_DIR}/07_pairplot_grades.png")
plt.close()

print("\nAll EDA figures saved to:", FIG_DIR)
