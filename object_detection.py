import numpy as np
import cv2
from ultralytics import YOLO

# cap = cv2.VideoCapture("dogs.mp4")

cap = cv2.VideoCapture(0)

model = YOLO("yolov8m.pt")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

    result = results[0]

    names = result.names
    bboxes = result.boxes.xyxy.detach().cpu().numpy().astype(int)
    class_indices = result.boxes.cls.detach().cpu().numpy().astype(int)

    for cls_idx, bbox in zip(class_indices, bboxes):
        (x1, y1, x2, y2) = bbox

        cls = names[cls_idx]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, cls, (x1, y1 - 5), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 225), 2)

    cv2.imshow("frame", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
