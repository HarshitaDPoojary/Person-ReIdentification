import cv2
from yolo_detector import YoloDetector


detector = YoloDetector(
    model_path="models/best.pt",
    confidence=0.8,
    iou=0.5,
    # class_list=["ball","player", "goalkeeper", "referee"] #classes identified by inference: result = model("image.png")
    class_list=["player", "goalkeeper"]

)

img_path = "image.png"
img = cv2.imread(img_path)
detections = detector.detect(img)

# Draw detections
for (x, y, w, h), class_id, conf, class_name in detections:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(img, f"{class_name} {conf:.2f}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.imshow("Filtered Detections", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
