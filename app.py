"""
ArvyaX Flask API (Bonus)
Run: python app.py
POST /predict — single prediction
POST /batch  — batch predictions
GET  /health — health check
"""

from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# ─── Load models on startup ───
model = None

def load_model():
    global model
    if not os.path.exists("models/tfidf.pkl"):
        return False
    from pipeline import ArvyaXModel
    model = ArvyaXModel().load("models/")
    return True

# ─── Routes ───

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None
    })

@app.route("/predict", methods=["POST"])
def predict_single():
    """
    Single prediction endpoint.
    
    Body (JSON):
    {
        "journal_text": "Feeling a bit anxious today",
        "ambience_type": "forest",
        "duration_min": 20,
        "sleep_hours": 6,
        "energy_level": 4,
        "stress_level": 7,
        "time_of_day": "morning",
        "previous_day_mood": "neutral",
        "face_emotion_hint": "neutral",
        "reflection_quality": "medium"
    }
    """
    if model is None:
        return jsonify({"error": "Model not loaded. Run predict.py first to train and save the model."}), 503

    data = request.json
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    # Build single-row DataFrame
    df = pd.DataFrame([data])
    df = df.fillna({
        "journal_text": "",
        "ambience_type": "unknown",
        "duration_min": 20,
        "sleep_hours": 7,
        "energy_level": 5,
        "stress_level": 5,
        "time_of_day": "morning",
        "previous_day_mood": "neutral",
        "face_emotion_hint": "neutral",
        "reflection_quality": "medium"
    })

    from pipeline import ArvyaXModel
    from decision_engine import decide, generate_message

    predictions = model.predict(df)

    result = decide(
        predicted_state=predictions["predicted_state"][0],
        intensity=int(predictions["predicted_intensity"][0]),
        stress_level=float(data.get("stress_level", 5)),
        energy_level=float(data.get("energy_level", 5)),
        time_of_day=str(data.get("time_of_day", "morning")),
        uncertain=int(predictions["uncertain_flag"][0])
    )

    message = generate_message(
        state=predictions["predicted_state"][0],
        action=result["what_to_do"],
        intensity=int(predictions["predicted_intensity"][0]),
        uncertain=int(predictions["uncertain_flag"][0])
    )

    return jsonify({
        "predicted_state": predictions["predicted_state"][0],
        "predicted_intensity": int(predictions["predicted_intensity"][0]),
        "confidence": float(predictions["confidence"][0]),
        "uncertain_flag": int(predictions["uncertain_flag"][0]),
        "what_to_do": result["what_to_do"],
        "when_to_do": result["when_to_do"],
        "supportive_message": message
    })


@app.route("/batch", methods=["POST"])
def predict_batch():
    """Batch prediction from JSON array."""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.json
    if not isinstance(data, list):
        return jsonify({"error": "Expected JSON array"}), 400

    from decision_engine import apply_decision_engine

    df = pd.DataFrame(data).fillna({
        "journal_text": "",
        "ambience_type": "unknown",
        "duration_min": 20,
        "sleep_hours": 7,
        "energy_level": 5,
        "stress_level": 5,
        "time_of_day": "morning",
        "previous_day_mood": "neutral",
        "face_emotion_hint": "neutral",
        "reflection_quality": "medium"
    })

    predictions = model.predict(df)
    what_list, when_list, msg_list = apply_decision_engine(df, predictions)

    results = []
    for i in range(len(df)):
        results.append({
            "predicted_state": predictions["predicted_state"][i],
            "predicted_intensity": int(predictions["predicted_intensity"][i]),
            "confidence": float(predictions["confidence"][i]),
            "uncertain_flag": int(predictions["uncertain_flag"][i]),
            "what_to_do": what_list[i],
            "when_to_do": when_list[i],
            "supportive_message": msg_list[i]
        })

    return jsonify(results)


if __name__ == "__main__":
    print("🌿 ArvyaX API starting...")
    if load_model():
        print("✅ Model loaded successfully")
    else:
        print("⚠️  Models not found. Run: python predict.py --train train.xlsx --test test.xlsx first")
    app.run(host="0.0.0.0", port=5000, debug=False)
