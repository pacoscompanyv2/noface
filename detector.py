# Busqueda de rostros mas tolerante para fotos propias (celular o camara)
import cv2

detectores = [cv2.CascadeClassifier(cv2.data.haarcascades + nombre) for nombre in
              ('haarcascade_frontalface_default.xml', 'haarcascade_frontalface_alt2.xml')]


def buscar_rostro(gray):
    """Regresa (x, y, ancho, alto) del rostro mas grande, o None."""
    # Las fotos muy grandes se reducen solo para buscar el rostro
    escala = min(1.0, 1000 / max(gray.shape))
    chica = cv2.resize(gray, None, fx=escala, fy=escala)
    # Segundo intento con mas contraste, util con poca luz
    for imagen in (chica, cv2.equalizeHist(chica)):
        for detector in detectores:
            faces = detector.detectMultiScale(imagen, 1.1, 6, minSize=(min(imagen.shape) // 6,) * 2)
            if len(faces) > 0:
                caja = max(faces, key=lambda r: r[2] * r[3])
                return tuple(int(v / escala) for v in caja)
    return None
