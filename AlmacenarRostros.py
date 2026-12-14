import cv2
import os
import imutils
import time

listaPersonas = ['Alessandro', 'Diego', 'Jared', 'Marely', 'Mauricio']

dataPath = f'{os.getcwd()}/data'

for nombrePersona in listaPersonas:
    rostrosPath = dataPath + '/' + nombrePersona

    os.makedirs(rostrosPath, exist_ok=True)
    # CAMBIO: las carpetas ya existen, se revisa cuantas fotos faltan
    count = len([a for a in os.listdir(rostrosPath) if a.startswith('rostro_')])

    if count < 500:
        separador = "=" * (len(str(rostrosPath)) + 17)
        print(f"{separador}\nCarpeta: {rostrosPath}\n{separador}")
        input(f"Presiona Enter cuando {nombrePersona} este frente a la camara...")

        seconds = 5
        while True:
            print(f"*********** ABRIENDO CAMARA EN {seconds} **********")
            if seconds == 0: break
            seconds -= 1
            time.sleep(1)
        cap = cv2.VideoCapture(0)  # CAMBIO: CAP_DSHOW es solo de Windows
        faceClassif = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        while True:

            ret, frame = cap.read()
            if ret == False: break
            frame = imutils.resize(frame, width=640)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            auxFrame = frame.copy()

            faces = faceClassif.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                rostro = auxFrame[y:y + h, x:x + w]
                rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(rostrosPath + '/rostro_{}.jpg'.format(count), rostro)
                count = count + 1
            cv2.imshow('frame', frame)

            k = cv2.waitKey(1)
            if k == 27 or count >= 500:
                print(f"\n --- Se capturaron {count} Fotos ---")
                break

        cap.release()
        cv2.destroyAllWindows()