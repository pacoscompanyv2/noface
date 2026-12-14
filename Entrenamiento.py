import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from detector import buscar_rostro


images = []
labels = []
listaPersonas = ['Alessandro', 'Diego', 'Jared', 'Marely', 'Mauricio']

dataPath = f'{os.getcwd()}/recortes'

for nombrePersona in listaPersonas:
    rostrosPath = os.path.join(dataPath, nombrePersona)
    for filename in os.listdir(rostrosPath):
        img_path = os.path.join(rostrosPath, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:  # AGREGADO: ignora archivos que no son imagenes
            continue
        if img.shape != (150, 150):  # AGREGADO: recorta el rostro de fotos copiadas a mano
            caja = buscar_rostro(img)
            if caja is None:
                print(f'Sin rostro, se omite: {img_path}')
                continue
            x, y, w, h = caja
            img = cv2.resize(img[y:y + h, x:x + w], (150, 150))
        images.append(img)
        labels.append(nombrePersona)

# AGREGADO: todas las personas necesitan fotos
for nombrePersona in listaPersonas:
    total = labels.count(nombrePersona)
    print(f'{nombrePersona}: {total} fotos')
    if total < 10:
        raise SystemExit(f'Faltan fotos de {nombrePersona} (minimo 10)')

images = np.array(images)
labels = np.array(labels)

label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

X_train, X_test, y_train, y_test = train_test_split(images, labels_encoded, test_size=0.2, random_state=42)

X_train = X_train / 255.0
X_test = X_test / 255.0

model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 1)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dense(len(listaPersonas), activation='softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.fit(X_train.reshape(-1, 150, 150, 1), y_train, epochs=10, validation_data=(X_test.reshape(-1, 150, 150, 1), y_test))

# Guarda el modelo
# CAMBIO: en Keras 3 se usa export() para la carpeta de Docker
export_path = 'reconocimiento-rostro/1'
model.export(export_path)
# AGREGADO: archivo que usa PruebaModelo.py
os.makedirs('model', exist_ok=True)
model.save('model/modelo_entrenado.h5')
