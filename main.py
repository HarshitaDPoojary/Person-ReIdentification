import cv2
import time
from yolo_detector import YoloDetector
from tracker import Tracker

MODEL_PATH = "models/best.pt"
VIDEO_PATH = "input/15sec_input_720p.mp4"


def main():
    detector = YoloDetector(model_path=MODEL_PATH, confidence=0.8, iou=0.5, class_list=["player", "goalkeeper"])
    tracker = Tracker()

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Unable to open video file.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.perf_counter()

        # Detection
        detections = detector.detect(frame)

        # Tracking
        tracking_ids, boxes = tracker.track(detections, frame)

        # Draw tracks
        for track_id, (x1, y1, x2, y2) in zip(tracking_ids, boxes):
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])  # convert to int
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


        # Display FPS
        fps = 1 / (time.perf_counter() - start_time)
        cv2.putText(frame, f"FPS: {fps:.2f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Show frame
        cv2.imshow("YOLO + Deep SORT Tracking", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
