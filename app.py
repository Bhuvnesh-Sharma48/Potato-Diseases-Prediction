from flask import Flask, render_template, request, redirect, url_for
import os
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "potatoes.h5")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

CLASS_NAMES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

IMG_HEIGHT = 256
IMG_WIDTH = 256

# --- FIX ---
# The UPLOAD_FOLDER must be inside the 'static' folder
# so your HTML can display the image using url_for('static', ...)
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024  # 8 MB limit

def prepare_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == "":
            return redirect(request.url)
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        x = prepare_image(save_path)
        preds = model.predict(x)
        # handle binary or multi-class outputs
        if preds.ndim == 2 and preds.shape[1] > 1:
            idx = int(np.argmax(preds, axis=1)[0])
            prob = float(np.max(preds, axis=1)[0])
        else:
            # single-output sigmoid
            prob = float(preds[0][0])
            idx = 1 if prob > 0.5 else 0
        result = {"class": CLASS_NAMES[idx], "confidence": round(float(prob)*100, 2)}
        return render_template("index.html", result=result, filename=filename, classes=CLASS_NAMES)
    return render_template("index.html", result=None, filename=None, classes=CLASS_NAMES)

# This route is no longer needed as Flask automatically serves
# files from the 'static' directory.
# @app.route('/uploads/<filename>')
# def uploaded_file(filename):
#     return redirect(url_for('static', filename='uploads/' + filename))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8501)
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024  # 8 MB limit

def prepare_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == "":
            return redirect(request.url)
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        x = prepare_image(save_path)
        preds = model.predict(x)
        # handle binary or multi-class outputs
        if preds.ndim == 2 and preds.shape[1] > 1:
            idx = int(np.argmax(preds, axis=1)[0])
            prob = float(np.max(preds, axis=1)[0])
        else:
            # single-output sigmoid
            prob = float(preds[0][0])
            idx = 1 if prob > 0.5 else 0
        result = {"class": CLASS_NAMES[idx], "confidence": round(float(prob)*100, 2)}
        return render_template("index.html", result=result, filename=filename, classes=CLASS_NAMES)
    return render_template("index.html", result=None, filename=None, classes=CLASS_NAMES)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8501)
