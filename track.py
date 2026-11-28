import cv2
from ultralytics import YOLO

# Load the model you downloaded during the first test.
model = YOLO("yolo11n.pt")

# Open the sample video.
video = cv2.VideoCapture("road.webm")

if not video.isOpened():
    raise RuntimeError("Could not open road.webm. Check its location.")

try:
    while True:
        success, frame = video.read()

        if not success:
            break

        # COCO classes: person, bicycle, car, motorcycle, bus and truck.
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0, 1, 2, 3, 5, 7],
            device=0,
            verbose=False,
        )

        annotated_frame = results[0].plot()
        cv2.imshow("VisionGuard AI - Tracking", annotated_frame)

        # Press Q to close the video.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    video.release()
    cv2.destroyAllWindows()