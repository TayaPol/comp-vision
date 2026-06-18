import cv2
from ultralytics import YOLO

# Загружаем предобученную модель
model = YOLO('yolo26n.pt')  # автоматически скачается при первом запуске

# ID классов, которые считаем "транспортом" (по COCO)
VEHICLE_CLASSES = {1: 'bike', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

cap = cv2.VideoCapture('all_video/new_video.mp4')

if not cap.isOpened(): # проверяет успешность открытия файла
    print("Не удалось открыть видео")
    exit()

while True:
    ret, frame = cap.read() # ret - true/false (прочитан кадр или нет), frame - само изображение
    if not ret:
        print("Видео закончилось")
        break


    results = model(frame, verbose=False)  # verbose=False - не выводить логи,  содержит всю информацию о найденных объектах на кадре

    boxes = results[0].boxes # координаты найденных объектов
    vehicle_count = 0 # счетчик количества транспорта

    # Если есть какие-то объекты
    if boxes is not None:
        for box in boxes:
            # Координаты: xyxy — левый верхний и правый нижний углы
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist()) # x1, y1, x2, y2 – целые числа, определяющие прямоугольник вокруг объекта
            conf = float(box.conf[0]) # уверенность в верности определения объекта
            cls = int(box.cls[0]) # ID класса

            # Если класс - транспортное средство
            if cls in VEHICLE_CLASSES:
                vehicle_count += 1 # добавлем к счетчику еще один транспорт
                # label = f"{VEHICLE_CLASSES[cls]} {conf:.2f}" # извлекаем название класса
                # Рисуем прямоугольник
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                label = f"{VEHICLE_CLASSES[cls]}"
                # Подпись
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)

 # Выводим счётчик машин в левом верхнем углу
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
    # уменьшаем видео в три раза
    height, width = frame.shape[:2] # берем первые два значения (height, width)
    new_width = int(width / 3)
    new_height = int(height / 3)
    resized_frame = cv2.resize(frame, (new_width, new_height))


    cv2.imshow("Vehicle Detection", resized_frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()