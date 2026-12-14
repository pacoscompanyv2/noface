# Busca una foto, la muestra y le pregunta al modelo en Docker quien es.
# Uso:  python prueba.py pruebas/foto.jpg
import sys

import cv2
import numpy as np
import requests

from detector import buscar_rostro

listaPersonas = sorted(['Alessandro', 'Diego', 'Jared', 'Marely', 'Mauricio'])

SERVER_URL = 'http://localhost:8510/v1/models/reconocimiento-rostro:predict'


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else input('Ruta de la foto: ').strip().strip("'")
    foto = cv2.imread(ruta)
    if foto is None:
        sys.exit(f'No pude abrir la foto: {ruta}')

    gray = cv2.cvtColor(foto, cv2.COLOR_BGR2GRAY)
    if gray.shape == (150, 150):  # ya es un rostro recortado
        x, y, w, h = 0, 0, 150, 150
    else:
        caja = buscar_rostro(gray)
        if caja is None:
            sys.exit('No encontre un rostro en la foto.')
        x, y, w, h = caja

    rostro = cv2.resize(gray[y:y + h, x:x + w], (150, 150))
    entrada = (rostro / 255.0).reshape(1, 150, 150, 1)

    response = requests.post(SERVER_URL, json={'instances': entrada.tolist()})
    response.raise_for_status()
    prediction = response.json()['predictions'][0]
    indice = int(np.argmax(prediction))
    nombre = listaPersonas[indice]

    print(prediction)
    print(listaPersonas)
    print(indice)
    print('The predicted class is', nombre)

    grosor = max(2, max(gray.shape) // 250)
    cv2.rectangle(foto, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), grosor)
    escala = 700 / max(gray.shape)
    vista = cv2.resize(foto, None, fx=escala, fy=escala)
    cv2.putText(vista, f'{nombre} {prediction[indice]:.0%}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Resultado (presiona una tecla para cerrar)', vista)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
