from ultralytics import YOLO

class YoloDetector:
    def __init__(self, model_path, confidence=0.25, iou=0.7, class_list=None):
        """
        model_path : str      - Path to .pt model
        confidence  : float   - Confidence threshold
        iou         : float   - IoU threshold for NMS
        class_list  : list    - List of class names to detect (e.g., ['player']), default: all
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou = iou
        self.classList = class_list  # e.g., ["player", "ball"]

    def detect(self, image):
        """
        image : str (image path) or numpy array
        returns : list of (bbox, class_id, confidence, class_name)
        """
        results = self.model.predict(source=image, conf=self.confidence, iou=self.iou)
        result = results[0]
        return self.make_detections(result)

    def make_detections(self, result):
        boxes = result.boxes
        detections = []

        if boxes is None or boxes.cls is None:
            return detections

        for i in range(len(boxes)):
            x1, y1, x2, y2 = map(int, boxes.xyxy[i])
            w, h = x2 - x1, y2 - y1
            conf = float(boxes.conf[i])
            class_id = int(boxes.cls[i])
            class_name = result.names[class_id]

            if self.classList is not None and class_name not in self.classList:
                continue

            detections.append(((x1, y1, w, h), class_id, conf, class_name))
        return detections
