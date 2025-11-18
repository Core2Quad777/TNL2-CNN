import cv2
import numpy as np

def preprocess_input(x, v2=True, grayscale=False):
    """
    Подготовка изображения для модели.
    
    :param x: np.array, входное изображение
    :param v2: bool, использовать нормализацию [-1,1] (если True)
    :param grayscale: bool, если True - конвертировать в градации серого
    :return: np.array, нормализованное изображение
    """
    if grayscale and len(x.shape) == 3 and x.shape[2] == 3:
        # Конвертируем RGB в grayscale
        x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        x = np.expand_dims(x, -1)  # добавляем канал

    x = x.astype('float32') / 255.0

    if v2:
        x = x - 0.5
        x = x * 2.0

    return x

def _imread(image_path, grayscale=False):
    """
    Чтение изображения с помощью OpenCV.
    
    :param image_path: путь к файлу
    :param grayscale: True для чтения в градациях серого
    :return: np.array, RGB или grayscale
    """
    if grayscale:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        img = np.expand_dims(img, -1)  # добавляем канал
    else:
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def _imresize(image_array, size):
    """
    Изменение размера изображения.
    
    :param image_array: np.array
    :param size: tuple (ширина, высота)
    :return: np.array
    """
    return cv2.resize(image_array, size, interpolation=cv2.INTER_AREA)

def to_categorical(integer_classes, num_classes=2):
    """
    Преобразование меток в one-hot encoding.
    """
    integer_classes = np.asarray(integer_classes, dtype='int')
    num_samples = integer_classes.shape[0]
    categorical = np.zeros((num_samples, num_classes))
    categorical[np.arange(num_samples), integer_classes] = 1
    return categorical
