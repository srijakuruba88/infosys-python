import cv2
import json
import os

ZONES_FILE = "zones.json"
zones = []
drawing = False
ix, iy = -1, -1
frame = None
clone = None

# ------------------ Load & Save ------------------ #
def load_zones():
    if os.path.exists(ZONES_FILE):
        try:
            with open(ZONES_FILE, "r") as f:
                data = f.read().strip()
                if not data:
                    return []
                return json.loads(data)
        except json.JSONDecodeError:
            print("[WARN] zones.json corrupted. Resetting.")
            return []
    return []

def save_zones(zones):
    with open(ZONES_FILE, "w") as f:
        json.dump(zones, f, indent=4)
    print("[INFO] Zones saved:", zones)

# ------------------ Drawing Helpers ------------------ #
def redraw_all_zones(base_frame, zones):
    """Redraw all zones with labels on a fresh copy of base frame"""
    temp = base_frame.copy()
    for z in zones:
        (x1, y1) = z["topleft"]
        (x2, y2) = z["bottomright"]
        label = z["label"]

        # Draw rectangle
        cv2.rectangle(temp, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # Draw label clearly above rectangle
        cv2.putText(temp, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    return temp

def draw_zone(event, x, y, flags, param):
    global ix, iy, drawing, zones, frame, clone

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        temp_frame = redraw_all_zones(clone, zones)
        cv2.rectangle(temp_frame, (ix, iy), (x, y), (255, 0, 0), 2)
        cv2.imshow("Draw Zones", temp_frame)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        label = input("Enter label for this zone: ") or f"Zone {len(zones)+1}"
        zone = {
            "topleft": [ix, iy],
            "bottomright": [x, y],
            "label": label
        }
        zones.append(zone)

        updated = redraw_all_zones(clone, zones)
        cv2.imshow("Draw Zones", updated)

# ------------------ Main Function ------------------ #
def draw_and_save_zones(video_path=0):
    global frame, clone, zones
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot open video/camera.")
        return
    clone = frame.copy()
    zones = load_zones()  # load any existing zones

    cv2.imshow("Draw Zones", frame)
    cv2.setMouseCallback("Draw Zones", draw_zone)

    print("[INFO] Controls: draw with mouse | s=save | c=clear | q=quit")
    while True:
        display = redraw_all_zones(clone, zones)
        cv2.imshow("Draw Zones", display)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("s"):
            save_zones(zones)
            print("[INFO] Zones saved:", zones)
            break
        elif key == ord("c"):
            zones = []
            clone = frame.copy()
            print("[INFO] All zones cleared.")
        elif key == ord("q"):
            print("[INFO] Quit without saving.")
            break

    cap.release()
    cv2.destroyAllWindows()

# ------------------ Run ------------------ #
if __name__ == "__main__":
    choice = input("Use webcam (w) or video file (v)? ")
    if choice.lower() == "v":
        path = input("Enter full path of video: ")
        draw_and_save_zones(path)
    else:
        draw_and_save_zones(0)

