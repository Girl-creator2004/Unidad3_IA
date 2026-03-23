import numpy as np
import random

# 1. PARÁMETROS
acciones = ["arriba", "abajo", "izquierda", "derecha"]
q_table = np.zeros((3, 3, 4))  # estados (3x3) y 4 acciones

alpha = 0.1   # tasa de aprendizaje
gamma = 0.9   # factor de descuento
epsilon = 0.2 # exploración

meta = (2, 2)

# 2. FUNCIONES
def mover(estado, accion):
    x, y = estado

    if accion == 0 and x > 0: x -= 1       # arriba
    elif accion == 1 and x < 2: x += 1     # abajo
    elif accion == 2 and y > 0: y -= 1     # izquierda
    elif accion == 3 and y < 2: y += 1     # derecha

    return (x, y)

def recompensa(estado):
    if estado == meta:
        return 10
    else:
        return -1

# 3. ENTRENAMIENTO
for episodio in range(1000):
    estado = (0, 0)

    while estado != meta:
        x, y = estado

        # Exploración o explotación
        if random.uniform(0, 1) < epsilon:
            accion = random.randint(0, 3)
        else:
            accion = np.argmax(q_table[x, y])

        nuevo_estado = mover(estado, accion)
        r = recompensa(nuevo_estado)

        nx, ny = nuevo_estado

        # Fórmula Q-Learning
        q_table[x, y, accion] = q_table[x, y, accion] + alpha * (
            r + gamma * np.max(q_table[nx, ny]) - q_table[x, y, accion]
        )

        estado = nuevo_estado

# 4. PRUEBA (MEJOR RUTA)
print("=== Mejor ruta aprendida ===")

estado = (0, 0)
ruta = [estado]

while estado != meta:
    x, y = estado
    accion = np.argmax(q_table[x, y])
    estado = mover(estado, accion)
    ruta.append(estado)

print("Ruta:", ruta)