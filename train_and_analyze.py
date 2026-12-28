"""
Exploratory Data Analysis, Chart Generation, and Linear Regression Training.

Uses only NumPy, Pandas, and Matplotlib (no extra ML packages required).
Outputs:
  - static/charts/*.png   (EDA & model evaluation charts)
  - static/model_data.json (metrics, regression weights, summary stats)
  - static/data.js         (JS-wrapped version so index.html works via double-click)
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "students_performance.csv"
CHARTS_DIR = PROJECT_DIR / "static" / "charts"
STATIC_DIR = PROJECT_DIR / "static"

EDU_ORDER = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]

EDU_LABELS = {
    "some high school": "Some High School",
    "high school": "High School",
    "some college": "Some College",
    "associate's degree": "Associate's",
    "bachelor's degree": "Bachelor's",
    "master's degree": "Master's",
}

EDU_MAP = {level: idx for idx, level in enumerate(EDU_ORDER)}

# Clean rose/pink palette matching the web UI
COLORS = {
    "blue": "#db2777",       # primary rose-pink
    "blue_soft": "#f9a8d4",  # soft pink
    "teal": "#ec4899",       # bright blush pink
    "amber": "#9d174d",      # deep berry plum
    "slate": "#644b59",
    "dark": "#2d1b26",
    "muted": "#d8b4c7",
    "grid": "#f3dce6",
    "bg": "#ffffff",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": COLORS["bg"],
            "axes.facecolor": COLORS["bg"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": COLORS["dark"],
            "axes.labelsize": 10,
            "axes.labelcolor": COLORS["slate"],
            "xtick.color": COLORS["slate"],
            "ytick.color": COLORS["slate"],
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.22,
        }
    )


def fit_linear_regression(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Closed-form ordinary least squares using NumPy's lstsq."""
    ones = np.ones((X_train.shape[0], 1))
    design = np.hstack([ones, X_train])
    weights, _, _, _ = np.linalg.lstsq(design, y_train, rcond=None)
    return weights


def predict_linear(weights: np.ndarray, X: np.ndarray) -> np.ndarray:
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X]) @ weights


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    ss_res = float(np.sum(errors**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"r2": round(r2, 4), "mae": round(mae, 2), "rmse": round(rmse, 2)}


def make_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    feat["reading_score"] = df["reading score"].astype(float)
    feat["writing_score"] = df["writing score"].astype(float)
    feat["is_male"] = (df["gender"].str.lower() == "male").astype(float)
    feat["standard_lunch"] = (df["lunch"].str.lower() == "standard").astype(float)
    feat["test_prep_completed"] = (
        df["test preparation course"].str.lower() == "completed"
    ).astype(float)
    feat["parent_edu_level"] = df["parental level of education"].str.lower().map(EDU_MAP).fillna(2).astype(float)
    return feat


def style_clean_spines(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_eda_charts(df: pd.DataFrame) -> None:
    # 1. Score Distributions
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    subjects = [
        ("math score", "Math Score", COLORS["blue"]),
        ("reading score", "Reading Score", COLORS["teal"]),
        ("writing score", "Writing Score", COLORS["amber"]),
    ]
    for ax, (col, label, color) in zip(axes, subjects):
        vals = df[col].values
        ax.hist(vals, bins=18, color=color, alpha=0.82, edgecolor="white", linewidth=0.7)
        mean_val = vals.mean()
        ax.axvline(mean_val, color=COLORS["dark"], linestyle="--", linewidth=1.6)
        ax.text(
            mean_val + 1.4,
            ax.get_ylim()[1] * 0.94 if ax.get_ylim()[1] > 0 else 10,
            f"Mean: {mean_val:.1f}",
            fontsize=8.8,
            fontweight="bold",
            color=COLORS["dark"],
            va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.8),
        )
        ax.set_title(label)
        ax.set_xlabel("Score (0–100)")
        ax.set_xlim(10, 102)
        style_clean_spines(ax)
    axes[0].set_ylabel("Number of Students")
    fig.suptitle("Distribution of Student Exam Scores", fontsize=13.5, fontweight="bold", y=1.03, color=COLORS["dark"])
    fig.savefig(CHARTS_DIR / "score_distributions.png")
    plt.close(fig)

    # 2. Test Preparation Course Impact
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    prep_means = df.groupby("test preparation course")[["math score", "reading score", "writing score"]].mean()
    labels = ["Math", "Reading", "Writing"]
    none_vals = [prep_means.loc["none", c] for c in ["math score", "reading score", "writing score"]]
    comp_vals = [prep_means.loc["completed", c] for c in ["math score", "reading score", "writing score"]]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, none_vals, width=w, color=COLORS["muted"], label="No Test Prep", edgecolor="white")
    b2 = ax.bar(x + w / 2, comp_vals, width=w, color=COLORS["blue"], label="Completed Test Prep", edgecolor="white")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=COLORS["dark"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("Average Score")
    ax.set_ylim(0, 95)
    ax.set_title("Average Exam Scores by Test Preparation Status", pad=12)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    style_clean_spines(ax)
    ax.xaxis.grid(False)
    fig.savefig(CHARTS_DIR / "test_prep_impact.png")
    plt.close(fig)

    # 3. Lunch Type & Gender
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True)
    subject_cols = ["math score", "reading score", "writing score"]
    x = np.arange(3)
    w = 0.34

    # Lunch subplot
    lunch_means = df.groupby("lunch")[subject_cols].mean()
    b1 = axes[0].bar(x - w / 2, lunch_means.loc["free/reduced"].values, width=w, color="#e7cbd9", label="Free/Reduced Lunch")
    b2 = axes[0].bar(x + w / 2, lunch_means.loc["standard"].values, width=w, color=COLORS["teal"], label="Standard Lunch")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", fontsize=8.5, fontweight="bold", color=COLORS["dark"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Math", "Reading", "Writing"])
    axes[0].set_ylabel("Average Score")
    axes[0].set_ylim(0, 95)
    axes[0].set_title("Impact of Lunch Type")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.8)
    axes[0].xaxis.grid(False)
    style_clean_spines(axes[0])

    # Gender subplot
    gender_means = df.groupby("gender")[subject_cols].mean()
    b3 = axes[1].bar(x - w / 2, gender_means.loc["female"].values, width=w, color=COLORS["blue"], label="Female")
    b4 = axes[1].bar(x + w / 2, gender_means.loc["male"].values, width=w, color=COLORS["amber"], label="Male")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", fontsize=8.5, fontweight="bold", color=COLORS["dark"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Math", "Reading", "Writing"])
    axes[1].set_title("Average Scores by Gender")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.8)
    axes[1].xaxis.grid(False)
    style_clean_spines(axes[1])

    fig.savefig(CHARTS_DIR / "lunch_and_gender.png")
    plt.close(fig)

    # 4. Parental Education Level
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    df["average score"] = df[subject_cols].mean(axis=1)
    edu_means = df.groupby("parental level of education")["average score"].mean().reindex(EDU_ORDER)
    y_pos = np.arange(len(EDU_ORDER))
    bars = ax.barh(y_pos, edu_means.values, color=COLORS["blue"], alpha=0.88, height=0.62, edgecolor="white")
    for bar, val in zip(bars, edu_means.values):
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=9.5, fontweight="bold", color=COLORS["dark"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([EDU_LABELS[e] for e in EDU_ORDER])
    ax.set_xlabel("Average Score (Math, Reading & Writing)")
    ax.set_xlim(50, max(edu_means.values) + 7)
    ax.set_title("Overall Average Score by Parental Education Level", pad=12)
    ax.yaxis.grid(False)
    style_clean_spines(ax)
    fig.savefig(CHARTS_DIR / "parent_education.png")
    plt.close(fig)

    # 5. Correlation Heatmap
    corr_df = pd.DataFrame(
        {
            "Math": df["math score"],
            "Reading": df["reading score"],
            "Writing": df["writing score"],
            "Test Prep": (df["test preparation course"] == "completed").astype(int),
            "Std. Lunch": (df["lunch"] == "standard").astype(int),
            "Parent Edu": df["parental level of education"].map(EDU_MAP),
            "Male": (df["gender"] == "male").astype(int),
        }
    )
    corr = corr_df.corr()

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    im = ax.imshow(corr.values, cmap="PiYG_r", vmin=-1, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation", color=COLORS["slate"])

    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=32, ha="right", fontsize=9.5)
    ax.set_yticklabels(corr.index, fontsize=9.5)
    ax.grid(False)

    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.58 else COLORS["dark"]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8.8, fontweight="bold")

    ax.set_title("Feature Correlation Matrix", pad=12)
    fig.savefig(CHARTS_DIR / "correlation_heatmap.png")
    plt.close(fig)


def generate_model_charts(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    residuals = y_test - y_pred

    # 1. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.scatter(y_test, y_pred, alpha=0.62, s=34, color=COLORS["blue"], edgecolor="white", linewidth=0.45, label="Test students (n=200)")
    lims = [min(y_test.min(), y_pred.min()) - 4, min(104, max(y_test.max(), y_pred.max()) + 4)]
    ax.plot(lims, lims, linestyle="--", color=COLORS["dark"], linewidth=1.6, label="Perfect prediction (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Math Score")
    ax.set_ylabel("Predicted Math Score")
    ax.set_title("Actual vs. Predicted Math Scores (Test Set)", pad=12)
    ax.legend(frameon=False, loc="upper left")
    style_clean_spines(ax)
    fig.savefig(CHARTS_DIR / "actual_vs_predicted.png")
    plt.close(fig)

    # 2. Residuals Distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    axes[0].hist(residuals, bins=20, color=COLORS["teal"], alpha=0.84, edgecolor="white", linewidth=0.6)
    axes[0].axvline(0, color=COLORS["dark"], linestyle="--", linewidth=1.5)
    axes[0].set_title("Distribution of Prediction Errors")
    axes[0].set_xlabel("Residual (Actual − Predicted)")
    axes[0].set_ylabel("Number of Students")
    style_clean_spines(axes[0])

    axes[1].scatter(y_pred, residuals, alpha=0.6, s=30, color=COLORS["amber"], edgecolor="white", linewidth=0.4)
    axes[1].axhline(0, color=COLORS["dark"], linestyle="--", linewidth=1.5)
    axes[1].set_title("Residuals vs. Predicted Scores")
    axes[1].set_xlabel("Predicted Math Score")
    axes[1].set_ylabel("Residual (Points)")
    style_clean_spines(axes[1])

    fig.savefig(CHARTS_DIR / "residuals_plot.png")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing dataset at {DATA_PATH}. Run generate_dataset.py or place Kaggle's CSV there."
        )

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    df["average score"] = df[["math score", "reading score", "writing score"]].mean(axis=1)

    # EDA charts
    generate_eda_charts(df)

    # Train/test split (80/20, deterministic seed)
    rng = np.random.default_rng(42)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    split = int(0.8 * len(df))
    train_idx, test_idx = indices[:split], indices[split:]

    feat_df = make_feature_frame(df)

    # Model 1: Full Model (predict Math Score using Reading + Writing + Profile)
    full_cols = [
        "reading_score",
        "writing_score",
        "is_male",
        "standard_lunch",
        "test_prep_completed",
        "parent_edu_level",
    ]
    X_full = feat_df[full_cols].to_numpy()
    y_math = df["math score"].to_numpy(dtype=float)

    w_full = fit_linear_regression(X_full[train_idx], y_math[train_idx])
    full_train_pred = predict_linear(w_full, X_full[train_idx])
    full_test_pred = predict_linear(w_full, X_full[test_idx])

    full_metrics = {
        "train": regression_metrics(y_math[train_idx], full_train_pred),
        "test": regression_metrics(y_math[test_idx], full_test_pred),
    }

    # Model 2: Pre-Exam Baseline Models (profile only — no reading/writing leakage)
    profile_cols = ["is_male", "standard_lunch", "test_prep_completed", "parent_edu_level"]
    X_prof = feat_df[profile_cols].to_numpy()

    profile_models = {}
    profile_metrics = {}
    for key, col in [("math", "math score"), ("reading", "reading score"), ("writing", "writing score")]:
        y_col = df[col].to_numpy(dtype=float)
        w = fit_linear_regression(X_prof[train_idx], y_col[train_idx])
        tr_pred = predict_linear(w, X_prof[train_idx])
        te_pred = predict_linear(w, X_prof[test_idx])
        profile_models[key] = {
            "intercept": round(float(w[0]), 4),
            "weights": {c: round(float(val), 4) for c, val in zip(profile_cols, w[1:])},
        }
        profile_metrics[key] = {
            "train": regression_metrics(y_col[train_idx], tr_pred),
            "test": regression_metrics(y_col[test_idx], te_pred),
        }

    # Model evaluation charts (for Model 1: Full Math Score Predictor)
    generate_model_charts(y_math[test_idx], np.clip(full_test_pred, 0, 100))

    # Summary statistics for UI cards & chart takeaways
    prep_avg = df.groupby("test preparation course")["average score"].mean()
    prep_math = df.groupby("test preparation course")["math score"].mean()
    prep_reading = df.groupby("test preparation course")["reading score"].mean()
    prep_writing = df.groupby("test preparation course")["writing score"].mean()
    lunch_avg = df.groupby("lunch")["average score"].mean()
    gender_scores = df.groupby("gender")[["math score", "reading score", "writing score"]].mean()
    edu_avg = df.groupby("parental level of education")["average score"].mean().reindex(EDU_ORDER)

    corr_math_reading = float(df["math score"].corr(df["reading score"]))
    corr_math_writing = float(df["math score"].corr(df["writing score"]))
    corr_reading_writing = float(df["reading score"].corr(df["writing score"]))

    sample_rows = []
    for _, row in df.head(20).iterrows():
        sample_rows.append(
            {
                "gender": row["gender"],
                "group": row["race/ethnicity"],
                "parent_edu": EDU_LABELS.get(row["parental level of education"], row["parental level of education"]),
                "lunch": row["lunch"],
                "test_prep": row["test preparation course"],
                "math": int(row["math score"]),
                "reading": int(row["reading score"]),
                "writing": int(row["writing score"]),
                "average": round(float(row["average score"]), 1),
            }
        )

    payload = {
        "dataset": {
            "name": "Student Exam Performance (Sample CSV)",
            "rows": int(len(df)),
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "missing_values": int(df.isna().sum().sum()),
            "avg_math": round(float(df["math score"].mean()), 1),
            "avg_reading": round(float(df["reading score"].mean()), 1),
            "avg_writing": round(float(df["writing score"].mean()), 1),
            "avg_overall": round(float(df["average score"].mean()), 1),
            "test_prep_lift_avg": round(float(prep_avg["completed"] - prep_avg["none"]), 1),
            "test_prep_lift_math": round(float(prep_math["completed"] - prep_math["none"]), 1),
            "test_prep_lift_reading": round(float(prep_reading["completed"] - prep_reading["none"]), 1),
            "test_prep_lift_writing": round(float(prep_writing["completed"] - prep_writing["none"]), 1),
            "lunch_lift_avg": round(float(lunch_avg["standard"] - lunch_avg["free/reduced"]), 1),
            "male_math_avg": round(float(gender_scores.loc["male", "math score"]), 1),
            "female_math_avg": round(float(gender_scores.loc["female", "math score"]), 1),
            "female_reading_avg": round(float(gender_scores.loc["female", "reading score"]), 1),
            "female_writing_avg": round(float(gender_scores.loc["female", "writing score"]), 1),
            "male_writing_avg": round(float(gender_scores.loc["male", "writing score"]), 1),
            "edu_low_avg": round(float(edu_avg.loc["some high school"]), 1),
            "edu_high_avg": round(float(edu_avg.loc["master's degree"]), 1),
            "corr_math_reading": round(corr_math_reading, 2),
            "corr_math_writing": round(corr_math_writing, 2),
            "corr_reading_writing": round(corr_reading_writing, 2),
            "feature_means": {
                "reading_score": round(float(feat_df["reading_score"].mean()), 2),
                "writing_score": round(float(feat_df["writing_score"].mean()), 2),
                "is_male": round(float(feat_df["is_male"].mean()), 3),
                "standard_lunch": round(float(feat_df["standard_lunch"].mean()), 3),
                "test_prep_completed": round(float(feat_df["test_prep_completed"].mean()), 3),
                "parent_edu_level": round(float(feat_df["parent_edu_level"].mean()), 3),
            },
        },
        "models": {
            "full_math": {
                "label": "Math Score Predictor (With Practice Scores)",
                "target": "math score",
                "features": full_cols,
                "intercept": round(float(w_full[0]), 4),
                "weights": {c: round(float(val), 4) for c, val in zip(full_cols, w_full[1:])},
                "metrics": full_metrics,
            },
            "profile_only": {
                "label": "Pre-Exam Baseline (Profile Only)",
                "features": profile_cols,
                "models": profile_models,
                "metrics": profile_metrics,
            },
        },
        "edu_options": [{"value": idx, "label": EDU_LABELS[level]} for idx, level in enumerate(EDU_ORDER)],
        "sample_rows": sample_rows,
    }

    json_path = STATIC_DIR / "model_data.json"
    js_path = STATIC_DIR / "data.js"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    js_path.write_text(f"window.MODEL_DATA = {json.dumps(payload, indent=2)};\n", encoding="utf-8")

    print("Pipeline complete!")
    print(f"Dataset: {len(df)} students | Missing values: {payload['dataset']['missing_values']}")
    print(
        f"Full Math Model (Test):    R2 = {full_metrics['test']['r2']:.3f} | "
        f"MAE = {full_metrics['test']['mae']:.2f} | RMSE = {full_metrics['test']['rmse']:.2f}"
    )
    print(
        f"Profile Baseline (Math):   R2 = {profile_metrics['math']['test']['r2']:.3f} | "
        f"MAE = {profile_metrics['math']['test']['mae']:.2f} | RMSE = {profile_metrics['math']['test']['rmse']:.2f}"
    )
    print(f"Saved charts to {CHARTS_DIR}")
    print(f"Saved exported model data to {json_path} and {js_path}")


if __name__ == "__main__":
    main()
