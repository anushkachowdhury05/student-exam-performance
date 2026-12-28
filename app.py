"""
Optional lightweight Flask server for the Student Exam Performance demo.

You can also just double-click index.html directly without running this server.
Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import json
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "static" / "model_data.json"

app = Flask(__name__, static_folder="static", static_url_path="/static")


def load_model_data() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def predict_linear(model: dict, features: dict) -> float:
    score = model["intercept"]
    for key, weight in model["weights"].items():
        score += weight * float(features.get(key, 0.0))
    return max(0.0, min(100.0, round(score, 2)))


@app.route("/")
def home():
    return send_from_directory(PROJECT_DIR, "index.html")


@app.route("/api/model-info")
def model_info():
    return jsonify(load_model_data())


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "full")
    data = load_model_data()

    feats = {
        "reading_score": float(payload.get("reading_score", 68)),
        "writing_score": float(payload.get("writing_score", 67)),
        "is_male": 1.0 if str(payload.get("gender", "female")).lower() == "male" else 0.0,
        "standard_lunch": 1.0 if str(payload.get("lunch", "standard")).lower() == "standard" else 0.0,
        "test_prep_completed": 1.0 if str(payload.get("test_prep", "none")).lower() == "completed" else 0.0,
        "parent_edu_level": float(payload.get("parent_edu_level", 2)),
    }

    if mode == "profile":
        models = data["models"]["profile_only"]["models"]
        math = predict_linear(models["math"], feats)
        reading = predict_linear(models["reading"], feats)
        writing = predict_linear(models["writing"], feats)
        return jsonify(
            {
                "mode": "profile",
                "math": math,
                "reading": reading,
                "writing": writing,
                "average": round((math + reading + writing) / 3.0, 2),
            }
        )

    math = predict_linear(data["models"]["full_math"], feats)
    return jsonify({"mode": "full", "math": math})


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
