from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
CORS(app)

# Load model ONCE
model = tf.keras.models.load_model("cnn_model.h5")

IMG_SIZE = (128, 128)   # SAME as training

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]
    img = Image.open(file).convert("RGB")
    img = img.resize(IMG_SIZE)

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    label = "Dog 🐶" if prediction > 0.5 else "Cat 🐱"

    return jsonify({
        "prediction": label,
        "confidence": float(prediction)
    })

if __name__ == "__main__":
    app.run(debug=True)
