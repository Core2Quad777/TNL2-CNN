import cv2
import numpy as np
from keras.models import load_model, Model
from keras.preprocessing import image as keras_image
import matplotlib.pyplot as plt

from utils.datasets import get_labels
from utils.inference import detect_faces, draw_text, draw_bounding_box, apply_offsets, load_detection_model
from utils.preprocessor import preprocess_input

# -------------------------------
# Параметры и модели
# -------------------------------
detection_model_path = '../trained_models/detection_models/haarcascade_frontalface_default.xml'
emotion_model_path = '../trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5'
gender_model_path = '../trained_models/gender_models/simple_CNN.81-0.96.hdf5'

emotion_labels = get_labels('fer2013')
gender_labels = get_labels('imdb')

gender_offsets = (10, 10)
emotion_offsets = (0, 0)

face_detection = load_detection_model(detection_model_path)
emotion_classifier = load_model(emotion_model_path, compile=False)
gender_classifier = load_model(gender_model_path, compile=False)

emotion_target_size = emotion_classifier.input_shape[1:3]
gender_target_size = gender_classifier.input_shape[1:3]

font = cv2.FONT_HERSHEY_SIMPLEX

# -------------------------------
# Подготовка модели для получения активаций
# -------------------------------
# Список слоев, которые будем визуализировать
layer_outputs = [layer.output for layer in emotion_classifier.layers if 'conv' in layer.name or 'separable_conv' in layer.name]
activation_model = Model(inputs=emotion_classifier.input, outputs=layer_outputs)
layer_names = [layer.name for layer in emotion_classifier.layers if 'conv' in layer.name or 'separable_conv' in layer.name]

def show_activations(activations, layer_names):
    for layer_name, layer_activation in zip(layer_names, activations):
        n_features = layer_activation.shape[-1]  # количество feature maps
        size = layer_activation.shape[1]

        n_cols = min(n_features, 6)  # максимум 6 карт
        display_grid = np.zeros((size, n_cols * size))
        for col in range(n_cols):
            feature_map = layer_activation[0, :, :, col]
            feature_map -= feature_map.mean()
            feature_map /= (feature_map.std() + 1e-5)
            feature_map *= 64
            feature_map += 128
            feature_map = np.clip(feature_map, 0, 255).astype('uint8')
            display_grid[:, col * size : (col + 1) * size] = feature_map

        plt.figure(figsize=(12, 6))  # увеличенный размер окна
        plt.title(layer_name, fontsize=16)
        plt.imshow(display_grid, aspect='auto', cmap='viridis')
        plt.axis('off')
        print("Нажмите пробел для перехода к следующему слою...")
        plt.show(block=False)
        while True:
            if plt.waitforbuttonpress():  # ждем нажатия клавиши
                break
        plt.close()


# -------------------------------
# Веб-камера
# -------------------------------
cap = cv2.VideoCapture(0)
cv2.namedWindow("Press 's' to capture")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    display_frame = frame.copy()
    cv2.putText(display_frame, "Press 's' to capture, 'q' to quit", (10, 30), font, 0.7, (0,255,0), 2)
    cv2.imshow("Press 's' to capture", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(face_detection, gray_image)

        for face_coordinates in faces:
            # Gender
            x1, x2, y1, y2 = apply_offsets(face_coordinates, gender_offsets)
            rgb_face = rgb_image[y1:y2, x1:x2]
            try:
                rgb_face_resized = cv2.resize(rgb_face, (gender_target_size))
            except:
                continue
            rgb_face_resized = preprocess_input(rgb_face_resized, False)
            rgb_face_resized = np.expand_dims(rgb_face_resized, 0)
            gender_prediction = gender_classifier.predict(rgb_face_resized)
            gender_label_arg = np.argmax(gender_prediction)
            gender_text = gender_labels[gender_label_arg]

            # Emotion
            x1, x2, y1, y2 = apply_offsets(face_coordinates, emotion_offsets)
            gray_face = gray_image[y1:y2, x1:x2]
            try:
                gray_face_resized = cv2.resize(gray_face, (emotion_target_size))
            except:
                continue
            gray_face_resized = preprocess_input(gray_face_resized, True)
            gray_face_resized = np.expand_dims(gray_face_resized, 0)
            gray_face_resized = np.expand_dims(gray_face_resized, -1)

            # Визуализация работы каждого слоя
            activations = activation_model.predict(gray_face_resized)
            show_activations(activations, layer_names)

            emotion_prediction = emotion_classifier.predict(gray_face_resized)
            emotion_label_arg = np.argmax(emotion_prediction)
            emotion_text = emotion_labels[emotion_label_arg]

            # Цвет рамки
            color = (0, 0, 255) if gender_text == gender_labels[0] else (255, 0, 0)

            draw_bounding_box(face_coordinates, rgb_image, color)
            draw_text(face_coordinates, rgb_image, gender_text, color, 0, -20, 1, 2)
            draw_text(face_coordinates, rgb_image, emotion_text, color, 0, -50, 1, 2)

        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        cv2.imshow("Captured Result", bgr_image)
        cv2.waitKey(0)
        cv2.destroyWindow("Captured Result")

cap.release()
cv2.destroyAllWindows()
