import subprocess
import sys

def ejecutar_script(nombre_archivo):
    print(f"\n{'='*60}")
    print(f"INICIANDO FASE: {nombre_archivo}")
    print(f"{'='*60}\n")
    
    resultado = subprocess.run([sys.executable, nombre_archivo])
    
    if resultado.returncode != 0:
        print(f"\nError fatal al ejecutar {nombre_archivo}.")
        sys.exit(1)
    else:
        print(f"\nFase {nombre_archivo} completada.")

if __name__ == "__main__":
    print("Iniciando orquestador de DNN...")
    
    pipeline = [
        'data_processing.py', 
        'manual_dnn.py', 
        'automl_tuner.py'
    ]
    
    for script in pipeline:
        ejecutar_script(script)
        
    print("\nPipeline completado: Todos los modelos y graficos han sido generados.")