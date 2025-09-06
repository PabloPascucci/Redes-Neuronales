import tensorflow as tf
import pandas as pd

# Importando Datos
sales_df = pd.read_excel("ventas.xlsx")

# Creando el entrenamiento
x_train = sales_df['Temperature']
y_train = sales_df['Revenue']

# Creando Modelo
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(units=1, input_shape = [1]))

# model.summary()

# Compilación
model.compile(optimizer=tf.keras.optimizers.Adam(0.1), loss='mean_squared_error')

# Entrenamiento
epochs_hist = model.fit(x_train, y_train, epochs=1000)

# Predicción
Temp = 30
Revenue = model.predict([Temp])
print('La ganancia según la red neuronal será de: ', Revenue)



