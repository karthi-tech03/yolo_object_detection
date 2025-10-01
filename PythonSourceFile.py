from dotenv import load_dotenv
import torch.hub
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
from waitress import serve
import os
import pathlib

load_dotenv()

runtime_environment=os.getenv('RUNTIME_ENVIRONMENT')

if runtime_environment=='Development':
    temp = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath

app=Flask(__name__)
CORS(app,resources={r"/*":{"origins":"*"}}) 

model = torch.hub.load(
        "ultralytics_yolov5_master",
        "custom",
        path="models/{0}".format(os.getenv("MODEL_NAME")),
        source="local",
        force_reload=True
    )

def predict_image(image):
    image = Image.open(io.BytesIO(image.read()))
    # Perform inference
    results = model(image)
    detections=[]
    for result in results.xyxy[0]:
        detected_class = model.names[int(result[5])].split("-")
        # to check if duplicates present
        noun_list = []
        modifier_list = []

        if detected_class[0] in noun_list and detected_class[1] in modifier_list: pass
        else:
            detection_info = {
                "noun": detected_class[0],
                "modifier": detected_class[1],
                "matchingPercentage": float(result[4])
            }
            print(f"detections dict is {detection_info}")
            detections.append(detection_info)
    return detections

@app.route("/predict",methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No image provided'}), 404
    image = request.files['file']
    detections = predict_image(image)
    if detections:
        return jsonify(detections), 200
    else:
        print("No detections for given image")
        return jsonify({"Log": "Please recapture or upload material"}), 404

if __name__ == '__main__':
    port = int(os.getenv("PORT", 5000))  # Default to 5000 locally
    runtime_environment=os.getenv("RUNTIME_ENVIRONMENT")
    if runtime_environment== "Development":
        app.run(host="0.0.0.0", port=port, debug=True)
    else:
        serve(app,host="0.0.0.0",port=port,threads=10)