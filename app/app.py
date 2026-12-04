"""
Flask web app: upload a traffic-sign photo and get the predicted class.

    python app/app.py          ->  open http://127.0.0.1:5000
"""
import base64
import sys
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import TrafficSignPredictor  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
ALLOWED = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".webp"}

try:
    predictor = TrafficSignPredictor()
    load_error = None
except Exception as exc:  # noqa: BLE001 - shown on the page
    predictor, load_error = None, str(exc)


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"error": load_error, "results": None, "image": None,
           "model_name": predictor.meta["final_model_name"] if predictor else None,
           "n_classes": predictor.meta["num_classes"] if predictor else None}
    if request.method == "POST" and predictor:
        f = request.files.get("image")
        if not f or not f.filename:
            ctx["error"] = "Please choose an image file."
        elif Path(f.filename).suffix.lower() not in ALLOWED:
            ctx["error"] = "Unsupported file type. Use PNG, JPG, BMP, PPM or WEBP."
        else:
            raw = f.read()
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                ctx["error"] = "Could not read that image."
            else:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ctx["results"] = predictor.predict_array(rgb, top=3)
                ok, buf = cv2.imencode(".png", img)
                ctx["image"] = base64.b64encode(buf.tobytes()).decode()
    return render_template("index.html", **ctx)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
