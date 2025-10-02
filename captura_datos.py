import cv2
import mediapipe as mp
import os
import csv

# Configuración de MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Definir los nombres de las clases
GESTOS = ['Piedra', 'Papel', 'Tijeras']

# Crear carpeta para almacenar datos
if not os.path.exists('data'):
    os.makedirs('data')

# Archivo CSV para guardar los puntos clave
with open('data/gestos_data.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow([f'Landmark_{i}_x' for i in range(21)] + [f'Landmark_{i}_y' for i in range(21)] + ['Gesto'])

# Función para capturar puntos clave y almacenar en CSV
def capturar_datos():
    print("Iniciando captura de datos...")
    print("Pon la mano en forma de 'Piedra', 'Papel' o 'Tijeras' y presiona 'q' para capturar los puntos clave.")

    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convertir imagen a RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        # Dibujar los puntos clave y conexiones de la mano
        if results.multi_hand_landmarks:
            for landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS)

                # Extraer los puntos clave de la mano
                puntos_clave = []
                for landmark in landmarks.landmark:
                    puntos_clave.append(landmark.x)
                    puntos_clave.append(landmark.y)

                # Pedir al usuario el gesto actual
                cv2.putText(frame, "Presiona 'q' para capturar el gesto", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, "Gesto (Piedra/Papel/Tijeras): ", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Mostrar la imagen
                cv2.imshow('Captura de Gestos', frame)

                # Detectar si el usuario presionó 'q' para capturar el gesto
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    # Pedir al usuario el gesto que está realizando
                    print("Introduce el gesto (Piedra, Papel, Tijeras):")
                    gesto = input()
                    if gesto in GESTOS:
                        # Guardar los puntos clave y la etiqueta del gesto
                        with open('data/gestos_data.csv', mode='a', newline='') as file:
                            writer = csv.writer(file)
                            writer.writerow(puntos_clave + [gesto])
                        print(f"Gesto '{gesto}' guardado con éxito.")
                    else:
                        print("Gesto no válido. Por favor, usa Piedra, Papel o Tijeras.")
        
        # Salir del bucle si se presiona 'ESC' (Código 27)
        if cv2.waitKey(1) & 0xFF == 27:  # Código para 'ESC'
            break

    cap.release()
    cv2.destroyAllWindows()

# Iniciar la captura de datos
capturar_datos()
