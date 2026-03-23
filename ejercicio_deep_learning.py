import numpy as np
import tensorflow as tf
from tensorflow import keras #type: ignore

# 1. DATOS
# [horas_estudio, asistencia, tareas]
X = np.array([
    [2, 50, 3],
    [3, 60, 4],
    [4, 65, 5],
    [5, 70, 6],
    [6, 80, 7],
    [7, 85, 8],
    [8, 90, 9],
    [1, 40, 2],
    [9, 95, 10],
    [2, 55, 3]
])

# 0 = reprueba, 1 = aprueba
y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 0])

# 2. CREAR RED NEURONAL
modelo = keras.Sequential([
    keras.layers.Dense(8, activation='relu', input_shape=(3,)),  # capa oculta
    keras.layers.Dense(4, activation='relu'),                    # capa oculta
    keras.layers.Dense(1, activation='sigmoid')                  # salida
])

# 3. COMPILAR
modelo.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 4. ENTRENAR
modelo.fit(X, y, epochs=200, verbose=0)

# 5. ENTRADA DEL USUARIO
print("=== Predicción con Deep Learning ===")

horas = float(input("Horas de estudio: "))
asistencia = float(input("Asistencia (%): "))
tareas = float(input("Tareas entregadas: "))

nuevo = np.array([[horas, asistencia, tareas]])

# 6. PREDICCIÓN
pred = modelo.predict(nuevo)

if pred[0][0] > 0.5:
    print("El estudiante APRUEBA")
else:
    print("El estudiante REPRUEBA")

print("Probabilidad:", pred[0][0])