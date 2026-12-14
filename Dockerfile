FROM tensorflow/serving
COPY ./reconocimiento-rostro /models/reconocimiento-rostro
ENV MODEL_NAME=reconocimiento-rostro
