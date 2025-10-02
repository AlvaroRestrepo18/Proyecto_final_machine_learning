import cv2
import mediapipe as mp
import random
import pygame
import numpy as np
import time

# Inicializar MediaPipe Hands y Pygame
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

pygame.init()

# Configuración de la ventana del juego
WIDTH, HEIGHT = 640, 480
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Atrapa las bolitas con tu mano")
clock = pygame.time.Clock()

# Colores
WHITE = (255, 255, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)

# Variables del bloque (mano en la parte inferior)
hand_width = 100
hand_height = 20
hand_x = (WIDTH - hand_width) // 2
hand_y = HEIGHT - hand_height - 10  # fijo en la parte inferior

# Lista de objetos que caen
objects = [{"x": random.randint(0, WIDTH - 20), "y": -20, "speed": 5}]
object_radius = 20

# Puntuación
score = 0
font = pygame.font.SysFont(None, 30)

# Tiempo para dificultad
start_time = time.time()
difficulty_interval = 10  # cada 10 segundos aumenta dificultad

# Función para mostrar el puntaje
def mostrar_puntaje(score):
    score_text = font.render(f"Puntaje: {score}", True, WHITE)
    screen.blit(score_text, (10, 10))

# Función principal del juego
def juego_atrapar_objetos():
    global hand_x, score, objects, start_time

    cap = cv2.VideoCapture(0)
    print("¡Bienvenido al juego! Mueve tu mano para atrapar las bolitas con la línea verde.")

    running = True
    while running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Procesar imagen con MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        # Detectar mano y mover el bloque según el dedo índice
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                index_finger = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                hand_x = int(index_finger.x * WIDTH) - hand_width // 2
                hand_x = max(0, min(WIDTH - hand_width, hand_x))  # limitar a pantalla

        # --- Dificultad dinámica ---
        elapsed_time = time.time() - start_time
        if elapsed_time > difficulty_interval:
            start_time = time.time()
            # Añadir un nuevo objeto
            objects.append({
                "x": random.randint(0, WIDTH - object_radius),
                "y": -object_radius,
                "speed": 5 + score // 5
            })
            # Aumentar velocidad de todos los objetos
            for obj in objects:
                obj["speed"] += 1

        # Mover los objetos
        for obj in objects:
            obj["y"] += obj["speed"]

            # Si pasa sin atrapar → pierdes
            if obj["y"] > HEIGHT:
                print(f"¡Perdiste! Puntaje final: {score}")
                running = False

        # Comprobar colisiones (si el bloque atrapa la bola)
        for obj in objects:
            if (obj["y"] + object_radius > hand_y and
                obj["x"] + object_radius > hand_x and
                obj["x"] - object_radius < hand_x + hand_width):
                score += 1
                obj["y"] = -object_radius
                obj["x"] = random.randint(0, WIDTH - object_radius)

        # Mostrar la cámara como fondo
        frame_surface = pygame.surfarray.make_surface(np.rot90(frame_rgb))
        screen.blit(frame_surface, (0, 0))

        # Dibujar el bloque (mano abajo)
        pygame.draw.rect(screen, GREEN, (hand_x, hand_y, hand_width, hand_height))

        # Dibujar los objetos
        for obj in objects:
            pygame.draw.circle(screen, RED, (obj["x"], obj["y"]), object_radius)

        # Mostrar puntaje
        mostrar_puntaje(score)

        pygame.display.flip()

        # Eventos de Pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Controlar FPS
        clock.tick(30)

    # Liberar recursos
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()

# Ejecutar el juego
if __name__ == "__main__":
    juego_atrapar_objetos()
