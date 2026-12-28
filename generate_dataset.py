"""
Generate a realistic 1,000-row student exam performance dataset.

Schema matches the standard Kaggle StudentsPerformance.csv columns, so you can
replace data/students_performance.csv with the real CSV at any time and re-run
train_and_analyze.py without changing a single line of code.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_dataset(n_students: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    genders = rng.choice(["female", "male"], size=n_students, p=[0.52, 0.48])
    groups = rng.choice(
        ["group A", "group B", "group C", "group D", "group E"],
        size=n_students,
        p=[0.09, 0.19, 0.32, 0.26, 0.14],
    )
    parent_edu_levels = [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree",
    ]
    parent_edu = rng.choice(
        parent_edu_levels,
        size=n_students,
        p=[0.18, 0.20, 0.22, 0.22, 0.12, 0.06],
    )
    lunch = rng.choice(
        ["standard", "free/reduced"],
        size=n_students,
        p=[0.64, 0.36],
    )
    test_prep = rng.choice(
        ["none", "completed"],
        size=n_students,
        p=[0.64, 0.36],
    )

    edu_effect = {
        "some high school": -4.2,
        "high school": -2.5,
        "some college": 0.6,
        "associate's degree": 2.4,
        "bachelor's degree": 5.1,
        "master's degree": 7.0,
    }
    group_effect = {
        "group A": -3.0,
        "group B": -1.2,
        "group C": 0.0,
        "group D": 1.8,
        "group E": 4.2,
    }

    # Shared latent academic readiness + subject-specific variation
    base_ability = (
        rng.normal(66.0, 11.2, size=n_students)
        + np.array([edu_effect[e] for e in parent_edu])
        + np.array([group_effect[g] for g in groups])
        + np.where(lunch == "standard", 5.8, -4.9)
        + np.where(test_prep == "completed", 5.2, -1.6)
    )

    reading_score = (
        base_ability
        + np.where(genders == "female", 3.9, -3.5)
        + rng.normal(0.0, 4.6, size=n_students)
    )
    writing_score = (
        base_ability
        + 0.32 * (reading_score - base_ability)
        + np.where(genders == "female", 4.6, -4.0)
        + np.where(test_prep == "completed", 3.1, -0.5)
        + rng.normal(0.0, 3.8, size=n_students)
    )
    math_score = (
        base_ability
        + 0.42 * (reading_score - base_ability)
        + 0.34 * (writing_score - base_ability)
        + np.where(genders == "male", 5.4, -3.2)
        + rng.normal(0.0, 4.2, size=n_students)
    )

    df = pd.DataFrame(
        {
            "gender": genders,
            "race/ethnicity": groups,
            "parental level of education": parent_edu,
            "lunch": lunch,
            "test preparation course": test_prep,
            "math score": np.clip(np.rint(math_score), 0, 100).astype(int),
            "reading score": np.clip(np.rint(reading_score), 0, 100).astype(int),
            "writing score": np.clip(np.rint(writing_score), 0, 100).astype(int),
        }
    )
    return df


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "students_performance.csv"

    df = generate_dataset(n_students=1000, seed=42)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df.head().to_string(index=False))
