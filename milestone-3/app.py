# app.py
import os
import json
import sqlite3
import threading
import time
from collections import deque
from math import hypot

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect, url_for, session,
    Response, flash, jsonify, send_from_directory
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# --------------- Config ---------------
APP_SECRET = "replace_with_a_strong_secret"
UPLOAD_FOLDER = os.path.join("static", "uploads")
ZONES_FILE = "zones.json"
DB_FILE = "users.db"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --------------- Flask app -------------
app = Flask(__name__)
app.secret_key = APP_SECRET

# --------------- DB util ----------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT DEFAULT 'user'
        )
    """)
    conn.commit()
    conn.close()

init_db()

# --------------- Zones (json) -----------
if not os.path.exists(ZONES_FILE):
    with open(ZONES_FILE, "w") as f:
        json.dump([], f)

def load_zones():
    with open(ZONES_FILE, "r") as f:
        try:
            return json.load(f)
        except:
            return []

def save_zones(zones):
    with open(ZONES_FILE, "w") as f:
        json.dump(zones, f, indent=2)

# --------------- Video / detection setup ---------------
camera_lock = threading.Lock()
camera = None
video_source = 0  # webcam by default (int) or filepath (str)

# Try to load YOLOv5 (optional). If missing, we'll fallback to HOG person detector.
yolo_model = None
use_yolo = False
try:
    import torch
    # load small model (may download first time)
    yolo_model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    yolo_model.conf = 0.4  # confidence threshold
    use_yolo = True
    print("[INFO] YOLOv5 loaded (will be used for person detection).")
except Exception as e:
    print("[INFO] YOLOv5 not available, falling back to OpenCV HOG detector.", str(e))
    # fallback HOG
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Simple centroid-based tracker (stable IDs). Not DeepSORT but works without external deps.
class SimpleTracker:
    def __init__(self, max_lost=10, max_distance=80):
        self.next_id = 1
        self.objects = {}  # id -> (cx, cy)
        self.lost = {}     # id -> frames_lost
        self.max_lost = max_lost
        self.max_distance = max_distance

    def update(self, detections):
        """
        detections: list of (x1,y1,x2,y2)
        returns list of (id, (x1,y1,x2,y2), cx, cy)
        """
        centers = [(int((x1+x2)/2), int((y1+y2)/2)) for (x1,y1,x2,y2) in detections]
        assigned = {}
        results = []

        if len(self.objects) == 0:
            # create all
            for c, box in zip(centers, detections):
                oid = self.next_id
                self.next_id += 1
                self.objects[oid] = c
                self.lost[oid] = 0
                results.append((oid, box, c[0], c[1]))
            return results

        # match by nearest
        obj_ids = list(self.objects.keys())
        obj_centers = [self.objects[i] for i in obj_ids]
        used_det = set()
        used_obj = set()

        for di, det_c in enumerate(centers):
            best_dist = None
            best_oid = None
            for oi, oc in zip(obj_ids, obj_centers):
                if oi in used_obj:
                    continue
                d = hypot(det_c[0]-oc[0], det_c[1]-oc[1])
                if best_dist is None or d < best_dist:
                    best_dist = d
                    best_oid = oi
            if best_dist is not None and best_dist <= self.max_distance:
                # assign
                used_obj.add(best_oid)
                used_det.add(di)
                self.objects[best_oid] = det_c
                self.lost[best_oid] = 0
                results.append((best_oid, detections[di], det_c[0], det_c[1]))

        # unmatched detections -> new objects
        for i, det_c in enumerate(centers):
            if i in used_det:
                continue
            oid = self.next_id
            self.next_id += 1
            self.objects[oid] = det_c
            self.lost[oid] = 0
            results.append((oid, detections[i], det_c[0], det_c[1]))

        # mark lost objects
        for oid in list(self.objects.keys()):
            if oid not in [r[0] for r in results]:
                self.lost[oid] += 1
            if self.lost[oid] > self.max_lost:
                del self.objects[oid]
                del self.lost[oid]

        return results

tracker = SimpleTracker(max_lost=20, max_distance=120)

# store last detection results for UI endpoints
latest_detection_lock = threading.Lock()
latest_detection = {
    "timestamp": time.time(),
    "objects": [],  # list of (id, box, cx, cy)
    "frame": None,  # last frame with overlays (jpeg bytes)
}

def detect_people_and_track(frame):
    """
    returns list of boxes (x1,y1,x2,y2), and optionally ids assigned
    """
    boxes = []
    h, w = frame.shape[:2]
    if use_yolo and yolo_model is not None:
        # YOLO expects RGB
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = yolo_model(img, size=640)
        preds = results.pred[0]  # tensor: (n,6) [x1,y1,x2,y2,conf,cls]
        for *xyxy, conf, cls in preds.cpu().numpy():
            cls = int(cls)
            # person class in COCO is 0 for yolov5s? (model.names)
            name = results.names[cls]
            if name == "person":
                x1, y1, x2, y2 = map(int, xyxy)
                # clamp
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w-1, x2), min(h-1, y2)
                boxes.append((x1, y1, x2, y2))
    else:
        # HOG detector fallback
        rects, weights = hog.detectMultiScale(frame, winStride=(8,8), padding=(8,8), scale=1.05)
        for (x,y,ww,hh) in rects:
            x1, y1, x2, y2 = int(x), int(y), int(x+ww), int(y+hh)
            boxes.append((x1, y1, x2, y2))

    # update tracker
    tracked = tracker.update(boxes)
    return tracked

# --------------- Video streaming ---------------
def gen_frames():
    global camera, video_source
    while True:
        with camera_lock:
            if camera is None or not camera.isOpened():
                # sleep and continue so front-end keeps retrying
                time.sleep(0.1)
                continue
            ret, frame = camera.read()
        if not ret or frame is None:
            time.sleep(0.05)
            continue

        # detect & track (lightweight; does not block too long)
        tracked = detect_people_and_track(frame.copy())

        # overlay zones and ids on frame
        zones = load_zones()
        # draw zones
        for z in zones:
            # support both rectangle form and polygon; for now rectangles expected
            if "topleft" in z and "bottomright" in z:
                (x1,y1) = z["topleft"]
                (x2,y2) = z["bottomright"]
                color = (0,0,255)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                label = z.get("label","Zone")
                cv2.putText(frame, label, (x1, max(y1-8,10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            # legacy simple boxes with x1,y1,x2,y2
            elif "x1" in z:
                x1,y1,x2,y2 = z["x1"], z["y1"], z["x2"], z["y2"]
                cv2.rectangle(frame, (x1,y1),(x2,y2),(0,0,255),2)
                cv2.putText(frame, z.get("label","Zone"), (x1, max(y1-8,10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        # draw tracked boxes
        for oid, box, cx, cy in tracked:
            x1,y1,x2,y2 = box
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame, f"ID {oid}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            # small center
            cv2.circle(frame, (int(cx),int(cy)), 3, (0,255,0), -1)

        # store latest_detection
        with latest_detection_lock:
            latest_detection["timestamp"] = time.time()
            latest_detection["objects"] = tracked
        # encode
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        with latest_detection_lock:
            latest_detection["frame"] = frame_bytes

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --------------- Flask routes ---------------
@app.route('/')
def home():
    if "user" in session:
        return redirect(url_for("welcome"))
    return redirect(url_for("login"))

# ---- Auth ----
@app.route('/register', methods=["GET","POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","").strip()
        role = request.form.get("role","user").strip()
        if not username or not password:
            flash("Please fill all fields", "danger")
            return redirect(url_for("register"))
        hashed = generate_password_hash(password)
        try:
            conn = sqlite3.connect(DB_FILE, timeout=5)
            c = conn.cursor()
            c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                      (username, hashed, role))
            conn.commit()
            conn.close()
            flash("Registered successfully. Please login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already exists", "danger")
            return redirect(url_for("register"))
    return render_template("register.html")

@app.route('/login', methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","").strip()
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=?", (username,))
        user = c.fetchone()
        conn.close()
        if not user:
            flash("Invalid username or password", "danger")
            return redirect(url_for("login"))
        stored_pw = user[2]
        role = user[3] if len(user) > 3 else "user"
        # handle None stored password
        if not stored_pw:
            flash("Account has no password set", "danger")
            return redirect(url_for("login"))
        # hashed stored: check
        try:
            if check_password_hash(stored_pw, password):
                session["user"] = {"username": username, "role": role}
                return redirect(url_for("welcome"))
            else:
                flash("Invalid username or password", "danger")
                return redirect(url_for("login"))
        except Exception:
            # fallback plain-text (upgrade)
            if stored_pw == password:
                # upgrade to hashed
                hashed = generate_password_hash(password)
                conn = sqlite3.connect(DB_FILE)
                c = conn.cursor()
                c.execute("UPDATE users SET password=? WHERE username=?", (hashed, username))
                conn.commit()
                conn.close()
                session["user"] = {"username": username, "role": role}
                return redirect(url_for("welcome"))
            flash("Invalid username or password", "danger")
            return redirect(url_for("login"))
    return render_template("login.html")

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for("login"))

# ---- Dashboard / UI ----
@app.route('/welcome')
def welcome():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("welcome.html", username=session["user"]["username"], role=session["user"]["role"])

# ---- Upload video and webcam control ----
@app.route('/upload_video', methods=["POST"])
def upload_video():
    global camera, video_source
    if 'video' not in request.files:
        return jsonify({"success": False, "message": "No file uploaded"}), 400
    file = request.files['video']
    if file.filename == '':
        return jsonify({"success": False, "message": "No selected file"}), 400
    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)
    # switch video source
    with camera_lock:
        if camera is not None:
            try:
                camera.release()
            except:
                pass
        camera = cv2.VideoCapture(save_path)
    video_source = save_path
    return jsonify({"success": True, "message": "Video uploaded", "video_feed_url": url_for("video_feed")})

@app.route('/use_camera', methods=["POST"])
def use_camera():
    global camera, video_source
    cam_index = request.form.get("cam_index", "0")
    try:
        cam_index = int(cam_index)
    except:
        cam_index = 0
    with camera_lock:
        if camera is not None:
            try: camera.release()
            except: pass
        camera = cv2.VideoCapture(cam_index)
    video_source = cam_index
    return jsonify({"success": True, "message": "Webcam started", "video_feed_url": url_for("video_feed")})

@app.route('/video_feed')
def video_feed():
    # ensure camera started
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            # try to open default
            camera = cv2.VideoCapture(video_source)
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ---- Zones APIs ----
@app.route('/save_zone', methods=["POST"])
def save_zone():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "message": "No data"}), 400
    zones = load_zones()
    # normalize to rectangle expected form
    if "x1" in data and "y1" in data and "x2" in data and "y2" in data:
        z = {
            "label": data.get("label", data.get("name","Zone")),
            "topleft": [int(data["x1"]), int(data["y1"])],
            "bottomright": [int(data["x2"]), int(data["y2"])]
        }
    elif "topleft" in data and "bottomright" in data:
        z = {
            "label": data.get("label", data.get("name","Zone")),
            "topleft": [int(data["topleft"][0]), int(data["topleft"][1])],
            "bottomright": [int(data["bottomright"][0]), int(data["bottomright"][1])]
        }
    else:
        # fallback: accept whatever
        z = data
    zones.append(z)
    save_zones(zones)
    return jsonify({"success": True, "message": "Zone saved", "zone": z})

@app.route('/get_zones')
def get_zones():
    return jsonify(load_zones())

@app.route('/clear_zones', methods=["POST"])
def clear_zones():
    save_zones([])
    return jsonify({"success": True})

# ---- Counting / analysis endpoint ----
def point_in_rect(px, py, rect):
    x1,y1 = rect[0]
    x2,y2 = rect[1]
    left, right = min(x1,x2), max(x1,x2)
    top, bottom = min(y1,y2), max(y1,y2)
    return (px >= left and px <= right and py >= top and py <= bottom)

@app.route('/get_counts')
def get_counts():
    """
    Returns live counts per zone.
    Uses latest_detection stored by generator.
    """
    zones = load_zones()
    with latest_detection_lock:
        objects = latest_detection["objects"][:]  # list of (id, box, cx, cy)

    counts = {}
    # init counts
    for z in zones:
        label = z.get("label", "Zone")
        counts[label] = 0

    # for each object, check which zone center falls in and increment that zone
    for oid, box, cx, cy in objects:
        for z in zones:
            if "topleft" in z and "bottomright" in z:
                if point_in_rect(cx, cy, (tuple(z["topleft"]), tuple(z["bottomright"]))):
                    counts[z.get("label","Zone")] += 1
            elif "x1" in z:
                if point_in_rect(cx, cy, ((z["x1"], z["y1"]), (z["x2"], z["y2"]))):
                    counts[z.get("label","Zone")] += 1

    # return also timestamp
    return jsonify({"counts": counts, "ts": time.time()})

# ---- Admin: list users (simple) ----
@app.route('/admin')
def admin():
    if "user" not in session or session["user"]["role"] != "admin":
        return redirect(url_for("login"))
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, username, role FROM users")
    users = c.fetchall()
    conn.close()
    return render_template("admin.html", users=users)

# --------------- Run ---------------
if __name__ == "__main__":
    print("✅ Flask is starting at http://127.0.0.1:5000")
    app.run(debug=True, threaded=True)
