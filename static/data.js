window.MODEL_DATA = {
  "dataset": {
    "name": "Student Exam Performance (Sample CSV)",
    "rows": 1000,
    "train_rows": 800,
    "test_rows": 200,
    "missing_values": 0,
    "avg_math": 71.5,
    "avg_reading": 70.4,
    "avg_writing": 71.1,
    "avg_overall": 71.0,
    "test_prep_lift_avg": 8.5,
    "test_prep_lift_math": 8.0,
    "test_prep_lift_reading": 6.7,
    "test_prep_lift_writing": 10.6,
    "lunch_lift_avg": 11.3,
    "male_math_avg": 72.4,
    "female_math_avg": 70.8,
    "female_reading_avg": 73.8,
    "female_writing_avg": 76.0,
    "male_writing_avg": 65.6,
    "edu_low_avg": 67.8,
    "edu_high_avg": 79.1,
    "corr_math_reading": 0.89,
    "corr_math_writing": 0.86,
    "corr_reading_writing": 0.93,
    "feature_means": {
      "reading_score": 70.42,
      "writing_score": 71.07,
      "is_male": 0.477,
      "standard_lunch": 0.642,
      "test_prep_completed": 0.338,
      "parent_edu_level": 2.042
    }
  },
  "models": {
    "full_math": {
      "label": "Math Score Predictor (With Practice Scores)",
      "target": "math score",
      "features": [
        "reading_score",
        "writing_score",
        "is_male",
        "standard_lunch",
        "test_prep_completed",
        "parent_edu_level"
      ],
      "intercept": -2.9204,
      "weights": {
        "reading_score": 0.5367,
        "writing_score": 0.442,
        "is_male": 10.1312,
        "standard_lunch": 0.4979,
        "test_prep_completed": -0.1086,
        "parent_edu_level": 0.0504
      },
      "metrics": {
        "train": {
          "r2": 0.9117,
          "mae": 3.43,
          "rmse": 4.25
        },
        "test": {
          "r2": 0.9041,
          "mae": 3.45,
          "rmse": 4.45
        }
      }
    },
    "profile_only": {
      "label": "Pre-Exam Baseline (Profile Only)",
      "features": [
        "is_male",
        "standard_lunch",
        "test_prep_completed",
        "parent_edu_level"
      ],
      "models": {
        "math": {
          "intercept": 57.3541,
          "weights": {
            "is_male": 1.8947,
            "standard_lunch": 10.6531,
            "test_prep_completed": 7.2888,
            "parent_edu_level": 1.9862
          }
        },
        "reading": {
          "intercept": 61.4509,
          "weights": {
            "is_male": -7.1299,
            "standard_lunch": 10.3121,
            "test_prep_completed": 5.884,
            "parent_edu_level": 1.9053
          }
        },
        "writing": {
          "intercept": 61.7413,
          "weights": {
            "is_male": -9.9758,
            "standard_lunch": 10.4525,
            "test_prep_completed": 9.5904,
            "parent_edu_level": 2.0658
          }
        }
      },
      "metrics": {
        "math": {
          "train": {
            "r2": 0.24,
            "mae": 9.82,
            "rmse": 12.46
          },
          "test": {
            "r2": 0.3118,
            "mae": 9.47,
            "rmse": 11.93
          }
        },
        "reading": {
          "train": {
            "r2": 0.265,
            "mae": 10.01,
            "rmse": 12.4
          },
          "test": {
            "r2": 0.3297,
            "mae": 9.29,
            "rmse": 11.47
          }
        },
        "writing": {
          "train": {
            "r2": 0.3679,
            "mae": 9.67,
            "rmse": 11.99
          },
          "test": {
            "r2": 0.4551,
            "mae": 9.09,
            "rmse": 11.44
          }
        }
      }
    }
  },
  "edu_options": [
    {
      "value": 0,
      "label": "Some High School"
    },
    {
      "value": 1,
      "label": "High School"
    },
    {
      "value": 2,
      "label": "Some College"
    },
    {
      "value": 3,
      "label": "Associate's"
    },
    {
      "value": 4,
      "label": "Bachelor's"
    },
    {
      "value": 5,
      "label": "Master's"
    }
  ],
  "sample_rows": [
    {
      "gender": "male",
      "group": "group A",
      "parent_edu": "Bachelor's",
      "lunch": "free/reduced",
      "test_prep": "completed",
      "math": 65,
      "reading": 58,
      "writing": 56,
      "average": 59.7
    },
    {
      "gender": "female",
      "group": "group C",
      "parent_edu": "Some College",
      "lunch": "standard",
      "test_prep": "none",
      "math": 63,
      "reading": 74,
      "writing": 65,
      "average": 67.3
    },
    {
      "gender": "male",
      "group": "group B",
      "parent_edu": "Master's",
      "lunch": "standard",
      "test_prep": "completed",
      "math": 91,
      "reading": 81,
      "writing": 82,
      "average": 84.7
    },
    {
      "gender": "male",
      "group": "group B",
      "parent_edu": "Associate's",
      "lunch": "free/reduced",
      "test_prep": "none",
      "math": 57,
      "reading": 50,
      "writing": 51,
      "average": 52.7
    },
    {
      "gender": "female",
      "group": "group D",
      "parent_edu": "Some High School",
      "lunch": "standard",
      "test_prep": "none",
      "math": 71,
      "reading": 68,
      "writing": 69,
      "average": 69.3
    },
    {
      "gender": "male",
      "group": "group C",
      "parent_edu": "Bachelor's",
      "lunch": "free/reduced",
      "test_prep": "none",
      "math": 68,
      "reading": 70,
      "writing": 64,
      "average": 67.3
    },
    {
      "gender": "male",
      "group": "group E",
      "parent_edu": "Some College",
      "lunch": "standard",
      "test_prep": "none",
      "math": 71,
      "reading": 75,
      "writing": 68,
      "average": 71.3
    },
    {
      "gender": "male",
      "group": "group C",
      "parent_edu": "Some High School",
      "lunch": "standard",
      "test_prep": "none",
      "math": 69,
      "reading": 67,
      "writing": 63,
      "average": 66.3
    },
    {
      "gender": "female",
      "group": "group D",
      "parent_edu": "Some High School",
      "lunch": "standard",
      "test_prep": "none",
      "math": 84,
      "reading": 99,
      "writing": 90,
      "average": 91.0
    },
    {
      "gender": "female",
      "group": "group C",
      "parent_edu": "Associate's",
      "lunch": "free/reduced",
      "test_prep": "none",
      "math": 57,
      "reading": 68,
      "writing": 67,
      "average": 64.0
    },
    {
      "gender": "female",
      "group": "group D",
      "parent_edu": "Some High School",
      "lunch": "standard",
      "test_prep": "none",
      "math": 85,
      "reading": 84,
      "writing": 90,
      "average": 86.3
    },
    {
      "gender": "male",
      "group": "group C",
      "parent_edu": "High School",
      "lunch": "free/reduced",
      "test_prep": "none",
      "math": 66,
      "reading": 64,
      "writing": 55,
      "average": 61.7
    },
    {
      "gender": "male",
      "group": "group C",
      "parent_edu": "Some High School",
      "lunch": "free/reduced",
      "test_prep": "completed",
      "math": 51,
      "reading": 50,
      "writing": 45,
      "average": 48.7
    },
    {
      "gender": "male",
      "group": "group E",
      "parent_edu": "Some College",
      "lunch": "free/reduced",
      "test_prep": "none",
      "math": 55,
      "reading": 58,
      "writing": 44,
      "average": 52.3
    },
    {
      "gender": "female",
      "group": "group C",
      "parent_edu": "Some College",
      "lunch": "standard",
      "test_prep": "none",
      "math": 63,
      "reading": 71,
      "writing": 72,
      "average": 68.7
    },
    {
      "gender": "female",
      "group": "group B",
      "parent_edu": "Some College",
      "lunch": "free/reduced",
      "test_prep": "none",
      "math": 56,
      "reading": 53,
      "writing": 54,
      "average": 54.3
    },
    {
      "gender": "male",
      "group": "group D",
      "parent_edu": "High School",
      "lunch": "free/reduced",
      "test_prep": "none",
      "math": 55,
      "reading": 53,
      "writing": 49,
      "average": 52.3
    },
    {
      "gender": "female",
      "group": "group D",
      "parent_edu": "Some High School",
      "lunch": "standard",
      "test_prep": "none",
      "math": 71,
      "reading": 81,
      "writing": 81,
      "average": 77.7
    },
    {
      "gender": "male",
      "group": "group A",
      "parent_edu": "Associate's",
      "lunch": "standard",
      "test_prep": "none",
      "math": 92,
      "reading": 88,
      "writing": 76,
      "average": 85.3
    },
    {
      "gender": "male",
      "group": "group C",
      "parent_edu": "High School",
      "lunch": "standard",
      "test_prep": "completed",
      "math": 80,
      "reading": 76,
      "writing": 73,
      "average": 76.3
    }
  ]
};
