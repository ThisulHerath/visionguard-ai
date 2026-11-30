import argparse

import cv2
from ultralytics import YOLO

parser = argparse.ArgumentParser(description="Count vehicles crossing a line in a video.")
parser.add_argument("video", nargs="?", default="road.webm", help="Path to a video file")
args = parser.parse_args()

model = YOLO("yolo11n.pt")
video = cv2.VideoCapture(args.video)

if not video.isOpened():
    raise RuntimeError(f"Could not open video: {args.video}")

# Position of the horizontal counting line as a fraction of frame height.
line_position = 0.5

# Remember each vehicle's previous position and the IDs already counted.
previous_positions = {}
counted_ids = set()

try:
    while True:
        success, frame = video.read()

        if not success:
            break

        height, width = frame.shape[:2]
        line_y = int(height * line_position)

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[2, 3, 5, 7],  # car, motorcycle, bus, truck
            device=0,
            verbose=False,
        )

        annotated_frame = results[0].plot()
        boxes = results[0].boxes

        if boxes.id is not None:
            for box in boxes:
                track_id = int(box.id.item())

                # Use the bottom-centre point of the vehicle's box.
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                centre_x = int((x1 + x2) / 2)
                bottom_y = int(y2)

                previous_y = previous_positions.get(track_id)

                if previous_y is not None and track_id not in counted_ids:
                    crossed_down = previous_y < line_y <= bottom_y
                    crossed_up = previous_y > line_y >= bottom_y

                    if crossed_down or crossed_up:
                        counted_ids.add(track_id)

                previous_positions[track_id] = bottom_y

                cv2.circle(
                    annotated_frame,
                    (centre_x, bottom_y),
                    5,
                    (0, 255, 255),
                    -1,
                )

        cv2.line(
            annotated_frame,
            (0, line_y),
            (width, line_y),
            (0, 0, 255),
            2,
        )

        cv2.putText(
            annotated_frame,
            f"Vehicles: {len(counted_ids)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow("VisionGuard AI - Vehicle Counter", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    video.release()
    cv2.destroyAllWindows()
