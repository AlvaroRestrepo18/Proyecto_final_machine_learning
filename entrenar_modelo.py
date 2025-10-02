import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib

# Cargar los datos desde el archivo CSV
df = pd.read_csv('data/gestos_data.csv')

# Separar los datos (puntos clave) y las etiquetas (gestos)
X = df.iloc[:, :-1].values  # Puntos clave
y = df.iloc[:, -1].values   # Gestos

# Dividir los datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Crear el modelo KNN y entrenarlo
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Hacer predicciones
y_pred = model.predict(X_test)

# Evaluar el modelo
accuracy = accuracy_score(y_test, y_pred)
print(f'Precisión del modelo: {accuracy * 100:.2f}%')

# Guardar el modelo entrenado (opcional)
joblib.dump(model, 'modelo_gestos.pkl')
