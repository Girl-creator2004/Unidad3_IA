from sklearn.tree import DecisionTreeClassifier # type: ignore

# 1. DATOS DE ENTRENAMIENTO
# [horas_estudio, asistencia, tareas]
X = [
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
]

# 0 = reprueba, 1 = aprueba
y = [0, 0, 0, 1, 1, 1, 1, 0, 1, 0]

# 2. CREAR MODELO
modelo = DecisionTreeClassifier()

# 3. ENTRENAR MODELO
modelo.fit(X, y)

# 4. ENTRADA DEL USUARIO
print("=== Predicción de Aprobación ===")

horas = float(input("Horas de estudio: "))
asistencia = float(input("Asistencia (%): "))
tareas = float(input("Tareas entregadas: "))

# 5. PREDICCIÓN
prediccion = modelo.predict([[horas, asistencia, tareas]])

# 6. RESULTADO
if prediccion[0] == 1:
    print("✅ El estudiante APRUEBA")
else:
    print("❌ El estudiante REPRUEBA")