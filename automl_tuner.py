import numpy as np
import tensorflow as tf
import keras_tuner as kt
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

print("\n--- INICIANDO FASE AUTOML ---")

X_train_tune = X_train[:100000]
y_train_tune = y_train[:100000]
X_val_tune = X_val[:20000]
y_val_tune = y_val[:20000]

def build_model(hp):
    model = Sequential()
    model.add(tf.keras.Input(shape=(X_train_tune.shape[1],)))

    hp_units1 = hp.Int('units_1', min_value=128, max_value=512, step=128)
    model.add(Dense(units=hp_units1, activation='relu'))
    model.add(BatchNormalization())

    hp_dropout1 = hp.Float('dropout_1', min_value=0.1, max_value=0.4, step=0.1)
    model.add(Dropout(hp_dropout1))

    hp_units2 = hp.Int('units_2', min_value=64, max_value=256, step=64)
    model.add(Dense(units=hp_units2, activation='relu'))
    model.add(BatchNormalization())

    model.add(Dense(1, activation='linear'))

    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])

    model.compile(optimizer=Adam(learning_rate=hp_learning_rate), loss='mse', metrics=['mae'])
    return model

print("2. Buscando la mejor arquitectura con Keras Tuner.")
tuner = kt.Hyperband(build_model,
                     objective='val_loss',
                     max_epochs=10,
                     factor=3,
                     directory='automl_local',
                     project_name='dnn_tabular')

stop_early = EarlyStopping(monitor='val_loss', patience=3)

tuner.search(X_train_tune, y_train_tune,
             epochs=10,
             validation_data=(X_val_tune, y_val_tune),
             callbacks=[stop_early],
             batch_size=1024)

best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print("\nMejor arquitectura encontrada:")
print(f"- Capa 1: {best_hps.get('units_1')} neuronas, Dropout: {best_hps.get('dropout_1')}")
print(f"- Capa 2: {best_hps.get('units_2')} neuronas")
print(f"- Learning Rate: {best_hps.get('learning_rate')}")

print("\n3. Entrenando el modelo final con el dataset completo.")
model_final = tuner.hypermodel.build(best_hps)

history_final = model_final.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=1024,
    callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
)

print("\n--- RESULTADO FINAL EN TEST (AUTOML) ---")
mse_f, mae_f = model_final.evaluate(X_test, y_test, batch_size=1024, verbose=0)
print(f"MSE: {mse_f:.4f} | MAE: {mae_f:.4f}")

print("\n4. Guardando gráfico final.")
plt.figure(figsize=(10,6))
plt.plot(history_final.history['loss'], 'g', label='Train MSE')
plt.plot(history_final.history['val_loss'], 'm--', label='Val MSE')
plt.title('Convergencia - Modelo Final AutoML')
plt.xlabel('Epocas')
plt.ylabel('Perdida (MSE)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('grafico_convergencia_automl.png')
print("Gráfico de convergencia AutoMl guardado.")