import numpy as np
from sklearn.cluster import KMeans # type: ignore
import matplotlib.pyplot as plt # type: ignore

# 1. DATOS (clientes)
# [edad, gasto_mensual, compras]
X = np.array([
    [22, 200, 3],
    [25, 220, 4],
    [23, 250, 5],
    [45, 800, 10],
    [50, 850, 9],
    [48, 900, 11],
    [30, 300, 6],
    [35, 400, 7],
    [60, 1000, 12],
    [28, 280, 5]
])

# 2. CREAR MODELO
kmeans = KMeans(n_clusters=3)

# 3. ENTRENAR MODELO
kmeans.fit(X)

# 4. RESULTADOS
print("=== Clasificación de clientes ===")
for i, cliente in enumerate(X):
    print(f"Cliente {i+1}: Grupo {kmeans.labels_[i]}")

# 5. NUEVO CLIENTE
print("\n=== Nuevo cliente ===")
edad = float(input("Edad: "))
gasto = float(input("Gasto mensual: "))
compras = float(input("Número de compras: "))

nuevo = np.array([[edad, gasto, compras]])
grupo = kmeans.predict(nuevo)

print(f"El cliente pertenece al grupo: {grupo[0]}")

# 6. VISUALIZACIÓN (2D)
# Usamos solo 2 variables para graficar: gasto vs compras
plt.scatter(X[:, 1], X[:, 2], c=kmeans.labels_)
plt.scatter(nuevo[:, 1], nuevo[:, 2], marker='x')

plt.xlabel("Gasto mensual")
plt.ylabel("Número de compras")
plt.title("Segmentación de clientes")

plt.show()