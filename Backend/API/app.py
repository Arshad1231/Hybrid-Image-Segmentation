from flask import Flask, request, jsonify
from PIL import Image
from model_loader import predict_mask

app = Flask(__name__)


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    image = Image.open(file).convert("RGB")

    mask = predict_mask(image)

    return jsonify({
        "prediction": mask
    })


if __name__ == "__main__":
    app.run(port=5000)