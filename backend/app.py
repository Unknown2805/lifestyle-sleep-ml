import hmac
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MODEL_PATH = BASE_DIR / "models" / "sleep_quality_model.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)

_artifact = None
_metadata = None


def load_artifacts():
    global _artifact, _metadata
    if MODEL_PATH.exists():
        _artifact = joblib.load(MODEL_PATH)
    else:
        _artifact = None
    if META_PATH.exists():
        _metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    else:
        _metadata = None


def ensure_model():
    """Latih model otomatis kalau belum ada (mis. saat pertama kali deploy)."""
    if not MODEL_PATH.exists():
        from train_model import train_and_save  # impor lambat, hanya bila perlu

        train_and_save()


ensure_model()
load_artifacts()


def compute_focus_index(sleep_score: float, profile: dict) -> dict:
    durasi = float(profile.get("Sleep Duration", 7.0))
    stres = float(profile.get("Stress Level", 5.0))
    aktivitas = float(profile.get("Physical Activity Level", 45.0))

    skor_durasi = float(np.clip((durasi / 8.0) * 100.0, 0.0, 100.0))
    skor_stres = float(np.clip((10.0 - stres) / 9.0 * 100.0, 0.0, 100.0))
    skor_aktivitas = float(np.clip((aktivitas / 60.0) * 100.0, 0.0, 100.0))

    indeks_fokus = (
        0.45 * (sleep_score * 10.0)
        + 0.25 * skor_durasi
        + 0.20 * skor_stres
        + 0.10 * skor_aktivitas
    )

    if indeks_fokus >= 80:
        kategori = "Optimal"
    elif indeks_fokus >= 60:
        kategori = "Cukup"
    else:
        kategori = "Perlu Pemulihan"

    return {
        "prediksi_kualitas_tidur": round(sleep_score, 2),
        "indeks_kesiapan_fokus": round(indeks_fokus, 1),
        "kategori_kesiapan": kategori,
        "komponen": {
            "tidur": round(sleep_score * 10.0, 1),
            "durasi": round(skor_durasi, 1),
            "stres": round(skor_stres, 1),
            "aktivitas": round(skor_aktivitas, 1),
        },
    }


def predict_profile(profile: dict) -> dict:
    if _artifact is None:
        raise RuntimeError("Model belum dilatih. Jalankan train_model.py terlebih dahulu.")

    model = _artifact["model"]
    cols = _artifact["feature_columns"]
    row = {col: profile.get(col) for col in cols}
    input_df = pd.DataFrame([row], columns=cols)

    raw_pred = float(model.predict(input_df)[0])
    sleep_score = float(np.clip(raw_pred, 1.0, 10.0))
    return compute_focus_index(sleep_score, profile)


@app.route("/")
def serve_index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": _artifact is not None,
            "best_model": _metadata["best_model"] if _metadata else None,
            "rows_after_cleaning": _metadata["rows_after_cleaning"] if _metadata else None,
        }
    )


@app.route("/api/feature-importance", methods=["GET"])
def feature_importance():
    if _metadata is None:
        return jsonify({"error": "Metadata model belum tersedia."}), 404
    return jsonify(
        {
            "best_model": _metadata.get("best_model"),
            "all_models": _metadata.get("all_models", []),
            "feature_importance": _metadata.get("feature_importance", []),
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    if not data:
        return jsonify({"error": "Payload JSON tidak boleh kosong."}), 400
    try:
        result = predict_profile(data)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/compare", methods=["POST"])
def compare():
    payload = request.get_json(silent=True) or {}
    baseline = payload.get("baseline")
    current = payload.get("current")
    if not baseline or not current:
        return jsonify({"error": "Field 'baseline' dan 'current' wajib dikirim."}), 400
    try:
        base_res = predict_profile(baseline)
        curr_res = predict_profile(current)
        return jsonify(
            {
                "baseline": base_res,
                "current": curr_res,
                "delta_tidur": round(
                    curr_res["prediksi_kualitas_tidur"] - base_res["prediksi_kualitas_tidur"], 2
                ),
                "delta_fokus": round(
                    curr_res["indeks_kesiapan_fokus"] - base_res["indeks_kesiapan_fokus"], 1
                ),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/retrain", methods=["POST"])
def retrain():
    # Nonaktif secara default. Aktifkan dengan mengisi env RETRAIN_TOKEN,
    # lalu kirim header "X-Retrain-Token" yang sama.
    token = os.environ.get("RETRAIN_TOKEN", "")
    sent = request.headers.get("X-Retrain-Token", "")
    if not token or not hmac.compare_digest(sent, token):
        return jsonify({"error": "Tidak diizinkan."}), 403
    try:
        from train_model import train_and_save

        metadata = train_and_save()
        load_artifacts()
        return jsonify({"status": "retrained", "metadata": metadata})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    # Hanya untuk pengembangan lokal. Di produksi dipakai gunicorn (lihat Procfile).
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
