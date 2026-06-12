import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture("video.mp4")

print(cap.isOpened())

while True:
    success, frame = cap.read()
    print("Frame Read:", success)

    if not success:
        break

    # Detect and track objects
    results = model.track(frame, persist=True)

    # Draw boxes and labels
    annotated_frame = results[0].plot()

    cv2.imshow("Object Detection and Tracking", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()