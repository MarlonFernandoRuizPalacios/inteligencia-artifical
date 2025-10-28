# -*- coding: utf-8 -*-
"""
Created on Wed May  7 11:14:00 2025

@author: Camilo
"""
# Importar TensorFlow y los módulos necesarios de Keras
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# Cargar el conjunto de datos MNIST (imágenes de dígitos escritos a mano y sus etiquetas)
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalizar los datos para que los valores estén entre 0 y 1, reescalando de 0-255 a 0-1
# y dándoles una dimensión adicional para el canal de color (28x28x1)
x_train = x_train.reshape((60000, 28, 28, 1)).astype('float32') / 255
x_test = x_test.reshape((10000, 28, 28, 1)).astype('float32') / 255

# Crear un modelo secuencial de red neuronal convolucional (CNN)
model = models.Sequential()

# Primera capa de convolución con 32 filtros de tamaño 3x3 y función de activación ReLU
# Define la forma de entrada como (28, 28, 1), que corresponde a imágenes de 28x28 píxeles en escala de grises
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))

# Agregar una capa de agrupamiento (pooling) 2x2 para reducir la dimensionalidad de la salida de la convolución
model.add(layers.MaxPooling2D((2, 2)))

# Segunda capa de convolución con 64 filtros de tamaño 3x3 y función de activación ReLU
model.add(layers.Conv2D(64, (3, 3), activation='relu'))

# Segunda capa de agrupamiento 2x2 para reducir aún más la dimensionalidad
model.add(layers.MaxPooling2D((2, 2)))

# Aplanar la salida de las capas de agrupamiento para conectarla a la capa completamente conectada (densa)
model.add(layers.Flatten())

# Capa densa completamente conectada con 64 neuronas y función de activación ReLU
model.add(layers.Dense(64, activation='relu'))

# Capa de salida con 10 neuronas (una por cada dígito, 0-9) y función de activación softmax para clasificación
model.add(layers.Dense(10, activation='softmax'))

# Compilar el modelo, usando el optimizador Adam, la pérdida de entropía cruzada categórica, y la métrica de precisión
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Entrenar el modelo en el conjunto de datos de entrenamiento durante 5 épocas
# Validar el rendimiento con los datos de prueba en cada época
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# Evaluar el modelo en el conjunto de datos de prueba para obtener la pérdida y la precisión
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f'\nPrecisión en datos de prueba: {test_acc}')

# Generar predicciones en el conjunto de datos de prueba
predictions = model.predict(x_test)

# Visualizar las primeras 9 imágenes de prueba junto con sus predicciones
plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')  # Mostrar la imagen en escala de grises
    plt.title(f'Predicción: {predictions[i].argmax()}')  # Mostrar la predicción más probable
    plt.axis('off')  # Ocultar los ejes para mejor visualización
plt.show()
