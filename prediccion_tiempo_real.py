import cv2
import mediapipe as mp
import joblib

# Cargar el modelo entrenado
model = joblib.load('modelo_gestos.pkl')

# Configuración de MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convertir imagen a RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS)

            puntos_clave = []
            for landmark in landmarks.landmark:
                puntos_clave.append(landmark.x)
                puntos_clave.append(landmark.y)

            # Realizar la predicción
            gesto_predicho = model.predict([puntos_clave])[0]

            # Mostrar la predicción en la pantalla
            cv2.putText(frame, f'Predicción: {gesto_predicho}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Mostrar la imagen con las anotaciones
    cv2.imshow('Predicción en Tiempo Real', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
