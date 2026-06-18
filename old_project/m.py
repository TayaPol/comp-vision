import cv2

# Загрузка изображения
img = cv2.imread('../all_photo/i.jpg') # цветная фотка
img_gray = cv2.imread('../all_photo/i.jpg', cv2.IMREAD_GRAYSCALE) # серая фотка
print(img_gray.shape)

#  Изменение размера
resized_img = cv2.resize(img_gray, (img_gray.shape[1] // 2, img_gray.shape[0] // 2))
print(resized_img.shape)


# Обрезка изображения:
cropped_img = img [100:600, 100:600]
print(cropped_img)

# Конвертация цветовых пространств:
# BGR в RGB
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# BGR в оттенки серого
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# BGR в HSV (тон, насыщенность, яркость)
hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


# Добавление текста
x, y = 900,70
cv2.putText(img, 'TAYA', (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)

# заблюренная фотка
median = cv2.GaussianBlur(resized_img, (5,5), 1)


# улучшение контраста
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_result = clahe.apply(resized_img)

# Метод Оцу убирает лишний шум (автоматически находит оптимальный порог)
ret, otsu = cv2.threshold(clahe_result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Порог: ", ret)


# выделение границ
edges = cv2.Canny(otsu, 200,200)

cv2.imshow('radiography', edges)

cv2.waitKey(0) # Ожидание нажатия клавиши
cv2.destroyAllWindows() # Закрытие всех окон

