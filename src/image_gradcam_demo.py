import cv2
import numpy as np
from keras.models import load_model

from utils.grad_cam import compile_gradient_function, compile_saliency_function, register_gradient, modify_backprop, calculate_guided_gradient_CAM
from utils.datasets import get_labels
from utils.inference import detect_faces, apply_offsets, load_detection_model, draw_bounding_box
from utils.preprocessor import preprocess_input

# -------------------------------
# Настройка модели
# -------------------------------
task = 'emotion'  # 'emotion' или 'gender'

if task == 'emotion':
    labels = get_labels('fer2013')
    offsets = (0, 0)
    model_filename = '../trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5'
elif task == 'gender':
    labels = get_labels('imdb')
    offsets = (30, 60)
    model_filename = '../trained_models/gender_models/gender_mini_XCEPTION.21-0.95.hdf5'

color = (0, 255, 0)

# Загрузка модели и детектора лиц
model = load_model(model_filename, compile=False)
target_size = model.input_shape[1:3]
detection_model_path = '../trained_models/detection_models/haarcascade_frontalface_default.xml'
face_detection = load_detection_model(detection_model_path)

# -------------------------------
# Веб-камера
# -------------------------------
cap = cv2.VideoCapture(0)
cv2.namedWindow("Press 's' to capture Grad-CAM")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    display_frame = frame.copy()
    cv2.putText(display_frame, "Press 's' to capture Grad-CAM, 'q' to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Press 's' to capture Grad-CAM", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_image = gray_image.astype('uint8')

        faces = detect_faces(face_detection, gray_image)
        for face_coordinates in faces:
            x1, x2, y1, y2 = apply_offsets(face_coordinates, offsets)
            gray_face = gray_image[y1:y2, x1:x2]

            # Resize и preprocess
            try:
                gray_face = cv2.resize(gray_face, target_size)
            except:
                continue
            gray_face = preprocess_input(gray_face, True)
            gray_face = np.expand_dims(gray_face, 0)
            gray_face = np.expand_dims(gray_face, -1)

            # Предсказание класса
            predicted_class = np.argmax(model.predict(gray_face))
            label_text = labels[predicted_class]

            # Grad-CAM
            gradient_function = compile_gradient_function(model, predicted_class, 'conv2d_6')
            register_gradient()
            guided_model = modify_backprop(model, 'GuidedBackProp', task)
            saliency_function = compile_saliency_function(guided_model, 'conv2d_6')

            guided_gradCAM = calculate_guided_gradient_CAM(gray_face, gradient_function, saliency_function)
            guided_gradCAM = cv2.resize(guided_gradCAM, (x2 - x1, y2 - y1))
            rgb_guided_gradCAM = np.repeat(guided_gradCAM[:, :, np.newaxis], 3, axis=2)
            rgb_image[y1:y2, x1:x2, :] = rgb_guided_gradCAM

            draw_bounding_box((x1, y1, x2 - x1, y2 - y1), rgb_image, color)

        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        cv2.imshow("Grad-CAM Result", bgr_image)
        cv2.imwrite('guided_gradCAM_capture.png', bgr_image)
        cv2.waitKey(0)
        cv2.destroyWindow("Grad-CAM Result")

cap.release()
cv2.destroyAllWindows()
