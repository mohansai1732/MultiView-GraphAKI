import json
import logging
import os
import sys
import threading
import traceback
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv()

app = Flask(__name__)

log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)

# Load optimal threshold from results if available (validated threshold = 0.13)
THRESHOLD_FILE = PROJECT_ROOT / "results" / "optimal_threshold.json"
OPTIMAL_THRESHOLD = 0.13
if THRESHOLD_FILE.exists():
    try:
        with open(THRESHOLD_FILE, "r", encoding="utf-8") as f:
            thresh_data = json.load(f)
            OPTIMAL_THRESHOLD = float(thresh_data.get("optimal_threshold", 0.13))
        print(f"Loaded optimal classification threshold: {OPTIMAL_THRESHOLD}")
    except Exception:
        pass

_engine = None
_engine_error = None
_engine_pid = os.getpid()
_engine_lock = threading.Lock()
_engine_ready = threading.Event()


def _load_engine() -> None:
    global _engine, _engine_error, _engine_pid
    try:
        with _engine_lock:
            if _engine is None or _engine_pid != os.getpid():
                import torch

                torch.set_num_threads(1)  # Optimize PyTorch CPU usage for web server
                from src.inference import InferenceEngine

                _engine = InferenceEngine()
                _engine_error = None
                _engine_pid = os.getpid()
    except Exception as exc:
        _engine_error = exc
        traceback.print_exc()
    finally:
        _engine_ready.set()


def get_engine():
    if _engine is not None and _engine_pid == os.getpid():
        return _engine
    if _engine_pid == os.getpid() and not _engine_ready.is_set():
        _engine_ready.wait(timeout=120)
    if _engine is None or _engine_pid != os.getpid():
        _load_engine()
    if _engine_error is not None:
        raise RuntimeError(f"Model initialization failed: {_engine_error}") from _engine_error
    return _engine


def _start_background_init() -> None:
    thread = threading.Thread(target=_load_engine, name="engine-warmup", daemon=True)
    thread.start()


_start_background_init()


@app.route("/health")
def health():
    if _engine_error is not None:
        return jsonify({"status": "error", "model_ready": False, "error": str(_engine_error)}), 500
    return jsonify({"status": "ok", "model_ready": _engine is not None}), 200


@app.route("/")
def index():
    return render_template("index.html", threshold_pct=round(OPTIMAL_THRESHOLD * 100))


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        engine = get_engine()
        risk_score = engine.predict(data)

        # Convert to percentage
        risk_percentage = round(risk_score * 100, 2)

        return jsonify({
            "success": True,
            "risk_score": risk_score,
            "risk_percentage": risk_percentage,
            "prediction_class": 1 if risk_score >= OPTIMAL_THRESHOLD else 0,
            "threshold": OPTIMAL_THRESHOLD,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    flask_env = os.environ.get("FLASK_ENV", "production")
    port = int(os.environ.get("PORT", 5000))

    print(f"Running on http://0.0.0.0:{port}")

    if flask_env == "development":
        os.environ["WERKZEUG_RUN_MAIN"] = "true"
        app.run(host="127.0.0.1", port=port)
    else:
        logging.getLogger("waitress.queue").setLevel(logging.ERROR)
        from waitress import serve

        serve(app, host="0.0.0.0", port=port, threads=8)
