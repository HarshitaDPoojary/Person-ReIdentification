from ultralytics import YOLO

model = YOLO("best.pt")
results = model("image.png")  # or a video path, webcam index, etc.
print(results)

results[0].show()  # visualize
