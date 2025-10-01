import io
from ultralytics import YOLO
from flask import Flask,request,jsonify
from PIL import Image

app=Flask(__name__)

#load model
model=YOLO("models/6Best.pt")

def predict_image(image):
    image=Image.open(io.BytesIO(image.read()))
    results=model(image)

    detections=[]
    for result in results:
        class_indices=result.boxes.cls.int().tolist()
        detections.extend([result.names[i] for i in class_indices])
    print(f"detected classes is {detections}")

    detected_classes = []
    if len(detections)==0: return detected_classes
    for string in detections:
        lst=string.split('-')
        detected_classes.append({"Noun":lst[0],"modifier":lst[1]})
    print(f"detections dict is {detected_classes}")
    return detected_classes

@app.route("/detect",methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({"Logs":"no file is found"}),400
    image=request.files['file']

    detected_dict=predict_image(image)
    if len(detected_dict)==0:
        return jsonify({"Log":"No Image Detections found for the given image"}),400

    return jsonify(detected_dict)

if __name__=="__main__":
    app.run(debug=True)