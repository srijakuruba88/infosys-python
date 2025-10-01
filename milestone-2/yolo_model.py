from ultralytics import YOLO

# Load YOLO model
def load_model():
    model = YOLO("yolov8n.pt")  # lightweight model
    return model
