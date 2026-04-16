import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

print("1. Cargando los datos procesados desde el disco.")
data = np.load('datos_procesados.npz')

X_train = data['X_train']
y_train = data['y_train']
X_val = data['X_val']
y_val = data['y_val']
X_test = data['X_test']
y_test = data['y_test']

print("2. Construyendo arquitectura DNN Manual.")
model_manual = Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1, activation='linear')
])

model_manual.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

print("3. Iniciando entrenamiento manual.")
history_manual = model_manual.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=1024,
    callbacks=[early_stop]
)

print("\n--- Evaluación Final en Conjunto de Prueba (Modelo Manual) ---")
mse_m, mae_m = model_manual.evaluate(X_test, y_test, batch_size=1024, verbose=0)
print(f"Error Cuadratico Medio (MSE) en Test: {mse_m:.4f}")
print(f"Error Absoluto Medio (MAE) en Test: {mae_m:.4f}\n")

print("4. Guardando grafico de convergencia.")
plt.figure(figsize=(10,6))
plt.plot(history_manual.history['loss'], label='Train MSE')
plt.plot(history_manual.history['val_loss'], label='Val MSE')
plt.title('Convergencia - Modelo Manual')
plt.xlabel('Epocas')
plt.ylabel('Perdida (MSE)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('grafico_convergencia_manual.png')
print("Gráfico de convergencia para modelo manual.")
