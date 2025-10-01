import cv2
import json
from yolo_model import load_model
from camera_utils import get_camera

def is_in_zone(x1, y1, x2, y2, zone):
    (zx1, zy1, zx2, zy2) = zone
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

def run_detection(video_source=0, zones_file="zones.json"):
    # Load model and zones
    model = load_model()
    try:
        with open(zones_file, "r") as f:
            zones = json.load(f)
    except FileNotFoundError:
        print("No zones found! Please draw zones first.")
        return

    cap = get_camera(video_source)
    if not cap:
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, stream=True)
        zone_counts = [0] * len(zones)

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if model.names[cls_id] == "person":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    for i, zone in enumerate(zones):
                        if is_in_zone(x1, y1, x2, y2, zone):
                            zone_counts[i] += 1

        # Draw zones with counts
        for i, zone in enumerate(zones):
            (zx1, zy1, zx2, zy2) = zone
            cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255, 0, 0), 2)
            cv2.putText(frame, f"Zone {i+1}: {zone_counts[i]}",
                        (zx1, zy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Crowd Count - YOLO", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # q or ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_detection(0)  # webcam
