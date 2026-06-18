import cv2

img = cv2.imread("../all_photo/many.jpg")
gray_img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

faces = cv2.CascadeClassifier("../models/faces.xml") # натренированная модель распознавания лиц
# находим координаты найденных объектов (лиц), насколько большие лица, количество объектов рядом
result = faces.detectMultiScale(img, scaleFactor=2.8, minNeighbors=5)

for (x, y, w, h) in result:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), thickness=3)

cv2.imshow("Люди", img)
cv2.waitKey(0)
