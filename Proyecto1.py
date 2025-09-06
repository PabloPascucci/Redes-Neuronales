import tensorflow as tf
import pandas as pd
import seaborn as sns

#Importando Datos
temperature_df = pd.read_excel("celsius_a_fahrenheit.xlsx")

#Visualización
sns.scatterplot(temperature_df, x=temperature_df['Celsius'], y=temperature_df['Fahrenheit'])

#Cargando Set de Datos
x_train = temperature_df['Celsius']
y_train = temperature_df['Fahrenheit']

#Creando el Modelo
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(units=1, input_shape=[1]))

# model.summary()

#Compilado
model.compile(optimizer=tf.keras.optimizers.Adam(1), loss='mean_squared_error')

#Entrenando el modelo
epochs_hist = model.fit(x_train, y_train, epochs=100)

# Evaluando al modelo
epochs_hist.history.keys()

# Predicción
temp_C = 0
temp_F = model.predict([temp_C])
print(temp_F)

temp_F = 9/5 * temp_C + 32
print(temp_F)


