# Student Exam Performance — Analysis & Score Predictor

A beginner-friendly Data Science & Machine Learning mini-project built with **Python, NumPy, Pandas, and Matplotlib**, paired with a clean interactive web demo.

## What's Included
- **Exploratory Data Analysis (`train_and_analyze.py`)**: Distribution plots, test preparation lift, lunch type and gender comparisons, parental education ranking, and a Pearson correlation matrix.
- **Two Linear Regression Models (built with `np.linalg.lstsq`)**:
  1. **Full Math Predictor**: Predicts Math score from Reading score, Writing score, and student profile (`Test R² = 0.90`, `MAE = ±3.45 pts`).
  2. **Pre-Exam Baseline**: Predicts Math, Reading, and Writing scores using only profile features to avoid score leakage (`Math Test R² = 0.31`, `MAE = ±9.47 pts`).
- **Interactive Demo Website (`index.html`)**: Works directly in the browser with live predictions, factor contribution bars, zoomable charts, model evaluation metrics, and a filterable data preview.

## Quick Start

### Option 1: Open Instantly (No Server Needed)
Double-click **`index.html`** in File Explorer to open the demo directly in Chrome, Edge, or Firefox.

### Option 2: Run With the Optional Flask Server
```bash
python app.py
```
Then open `http://127.0.0.1:5000`.

## Using the Real Kaggle Dataset
This project includes a 1,000-row sample CSV matching the standard `StudentsPerformance.csv` columns. To switch to the real Kaggle dataset:
1. Download `StudentsPerformance.csv` from Kaggle.
2. Replace `data/students_performance.csv` with it.
3. Re-run:
   ```bash
   python train_and_analyze.py
   ```
All charts, metrics, weights, and website predictions update automatically.

## Files
- `generate_dataset.py` — Generates the 1,000-row sample dataset.
- `train_and_analyze.py` — Runs EDA, saves charts to `static/charts/`, trains both models, and exports weights to `static/data.js` and `static/model_data.json`.
- `app.py` — Optional Flask backend exposing `/api/predict` and `/api/model-info`.
- `index.html`, `static/style.css`, `static/app.js` — Interactive frontend demo.
