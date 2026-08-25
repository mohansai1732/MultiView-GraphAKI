import json
import sys
import traceback
from pathlib import Path
from flask import Flask, request, jsonify, render_template

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
torch.set_num_threads(1) # Optimize PyTorch CPU usage for multithreaded web server

from src.inference import InferenceEngine

app = Flask(__name__)

import logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

engine = InferenceEngine()

# Load optimal threshold from results if available
THRESHOLD_FILE = PROJECT_ROOT / "results" / "optimal_threshold.json"
OPTIMAL_THRESHOLD = 0.18
if THRESHOLD_FILE.exists():
    try:
        with open(THRESHOLD_FILE, "r", encoding="utf-8") as f:
            thresh_data = json.load(f)
            OPTIMAL_THRESHOLD = float(thresh_data.get("optimal_threshold", 0.18))
        print(f"Loaded optimal classification threshold: {OPTIMAL_THRESHOLD}")
    except Exception as e:
        pass

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        risk_score = engine.predict(data)
        
        # Convert to percentage
        risk_percentage = round(risk_score * 100, 2)
        
        return jsonify({
            "success": True,
            "risk_score": risk_score,
            "risk_percentage": risk_percentage,
            "prediction_class": 1 if risk_score >= OPTIMAL_THRESHOLD else 0,
            "threshold": OPTIMAL_THRESHOLD
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

if __name__ == "__main__":
    flask_env = os.environ.get("FLASK_ENV", "production")
    port = int(os.environ.get("PORT", 5000))
    
    print(f"Running on http://localhost:{port}")
    
    if flask_env == "development":
        import os
        os.environ["WERKZEUG_RUN_MAIN"] = "true"
        app.run(host="127.0.0.1", port=port)
    else:
        import logging
        logging.getLogger('waitress.queue').setLevel(logging.ERROR)
        from waitress import serve
        serve(app, host="127.0.0.1", port=port, threads=8)
