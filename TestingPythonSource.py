import torch
from PIL import Image
import pathlib

temp = pathlib.PosixPath
pathlib.PosixPath=pathlib.WindowsPath

# Load the YOLOv5 model
model = torch.hub.load(
    "ultralytics_yolov5_master",  # YOLOv5 repository
    "custom",                     # Custom model
    path=r"/models/210Best.pt",  # Path to the model
    source="local",               # Load from local path
    force_reload=True             # Reload model if already loaded
)

image=Image.open(r"D:\python_project\PocML\Bow-Shackle-Test.jpg")
# Run inference on an imageBow-Shackle-Test.jpg
results = model(image)

# Extract bounding box coordinates
# Results are in the format [x_min, y_min, x_max, y_max, confidence, class]
detections = results.xyxy[0].cpu().numpy()  # Convert to NumPy array

# Loop through detections and extract coordinates
for detection in detections:
    x_min, y_min, x_max, y_max, confidence, class_id = detection
    print(f"Bounding Box: [{x_min}, {y_min}, {x_max}, {y_max}], Confidence: {confidence}, Class ID: {int(class_id)}")
