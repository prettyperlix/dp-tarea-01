import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import gc

print("1. Cargando y procesando datos de train.pkl")
df = pd.read_pickle('train.pkl')

# Requisito de la tarea: > 2.000.000 registros
df = df.sample(n=2000005, random_state=42)

for col in df.select_dtypes(include=['float64']).columns:
    df[col] = df[col].astype('float32')

features = [col for col in df.columns if col.startswith('f_')]
X = df[features]
y = df['target'].copy()

del df
gc.collect()

print("3. Normalización y limpieza.")
X.fillna(0, inplace=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X).astype('float32')

del X
gc.collect()

print("4. Creando particiones Train, Val, Test.")
# 15% para Test final
X_temp, X_test, y_temp, y_test = train_test_split(X_scaled, y, test_size=0.15, random_state=42)
del X_scaled, y
gc.collect()

# Del resto, 17.65% para Validación (~15% del total original)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)
del X_temp, y_temp
gc.collect()

print(f"Setup completado. Registros para entrenamiento: {X_train.shape[0]}")

print("5. Guardando particiones en el disco duro.")
np.savez_compressed('datos_procesados.npz', 
                    X_train=X_train, y_train=y_train, 
                    X_val=X_val, y_val=y_val, 
                    X_test=X_test, y_test=y_test)
print("Archivo con datos procesados guardado.")