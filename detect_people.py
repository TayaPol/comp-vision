import cv2
from ultralytics import YOLO


model = YOLO("yolo26n.pt")

id_coco = {0 : "human"}

cap = cv2.VideoCapture("all_video/people.mp4")

if not cap.isOpened():
    print("Не удалось открыть видео")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Видео завершилось")
        break
    result = model(frame, verbose=False)
    boxes = result[0].boxes
    count_human = 0
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            # conf = float(box.conf[0])
            cls = int(box.cls[0])
            print(int(box.cls[0]))

            if cls in id_coco:
                count_human += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                label = f"{id_coco[cls]}"
                cv2.putText(frame, label, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)


    cv2.putText(frame, f"Vehicles: {count_human}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
    height, width = frame.shape[:2] # берем первые два значения (height, width)
    new_width = int(width / 3)
    new_height = int(height / 3)
    resized_frame = cv2.resize(frame, (new_width, new_height))

    cv2.imshow("Vehicle Detection", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()