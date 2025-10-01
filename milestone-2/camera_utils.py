import cv2

def get_camera(source=0):
    """
    Returns a VideoCapture object.
    source = 0 -> webcam
    source = 'video.mp4' -> video file
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Error: Could not open camera/video.")
        return None
    return cap
