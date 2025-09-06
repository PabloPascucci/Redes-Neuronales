import tensorflow as tf
import pandas as pd
import numpy as np

# Importando Datos
house_df = pd.read_excel("precios_hogares.xlsx")

# Limpieza de Datos
selected_features = ['bedrooms','bathroom', 'sqft_living', 'sqft_lot', 'floors', 'sqft_Abov', 'sqft_base']

x = house_df[selected_features]
y = house_df['price']

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
x_scaled = scaler.fit_transform(x)

# Normalizando output
y = y.values.reshape(-1,1)
y_scaled = scaler.fit_transform(y)

# "Entrenamiento"
from sklearn.model_selection import train_test_split
x_train, x_text, y_train, y_text = train_test_split(x_scaled, y_scaled, test_size= 0.25)

# Definiendo Modelo
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Dense(units=100, activation='relu', input_shape=(7, )))
model.add(tf.keras.layers.Dense(units=100, activation='relu'))
model.add(tf.keras.layers.Dense(units=100, activation='relu'))
model.add(tf.keras.layers.Dense(units=1, activation='linear'))

# model.summary()

# Compilando el modelo
model.compile(optimizer='adam', loss='mean_squared_error')

# Entrenando el modelo
epochs_hist = model.fit(x_train, y_train, epochs=100, batch_size=50, validation_split= 0.2)

# Predicción
# Definir Hogar por predecir con sus respectivas entradas / inputs
# 'bedrooms','bathroom', 'sqft_living', 'sqft_lot', 'floors', 'sqft_Abov', 'sqft_base'
x_test_1 = np.array([[4,3,1960,5000,1,2000,3000]])

scaler_1 = MinMaxScaler()
x_test_scaled_1 = scaler_1.fit_transform(x_test_1)

# Haciendo la predicción
y_predict_1 = model.predict(x_test_scaled_1)

# Revirtiendo Escalado para apreciar el precio correctamente escalado
y_predict_1 = scaler.inverse_transform(y_predict_1)

print(f"El valor de la propiedad es de {y_predict_1}")



