# Fase 6 · Despliegue en Streamlit
Estimación del riesgo de pérdida de cosecha de café en municipios del Cauca (CRISP-DM)

Angie María Montilla López · Universidad del Cauca · Aprendizaje de Máquina en Bioinformática 2026-2

## Qué hace la app
Carga el modelo ya entrenado (Decision Tree de la Fase 4) y lo usa para predecir el nivel de riesgo BAJO, MEDIO o ALTO.
**La app no entrena nada:** solo lee el archivo `modelo/modelo_final_DecisionTree.joblib`.

Secciones: Inicio · Predicción individual · Predicción por lote · Resultados del modelo · Cómo decide el árbol · Límites y uso responsable.

## Archivos
| Archivo | Para qué sirve |
|---|---|
| `app.py` | Interfaz de Streamlit |
| `logica.py` | Carga del modelo, predicción y explicación de la ruta del árbol |
| `modelo/modelo_final_DecisionTree.joblib` | Modelo guardado (entrenado con 2020-2024, 168 registros) |
| `modelo/modelo_info.json` | Métricas, rangos y datos que muestra la app |
| `datos/ejemplos_2025.csv` | Registros reales de 2025 para probar |
| `assets/` | Logo, imagen de portada y árbol de decisión |
| `exportar_modelo.py` | Script que se ejecutó una vez para guardar el modelo (no lo usa la app) |
| `requirements.txt` | Librerías. `scikit-learn==1.9.1` es la misma versión con que se guardó el modelo |
| `.streamlit/config.toml` | Colores de la presentación |

## Probarla en el computador
```
pip install -r requirements.txt
streamlit run app.py
```

## Publicarla (Streamlit Community Cloud)
1. Subir esta carpeta a un repositorio de GitHub (todo el contenido en la raíz del repositorio).
2. Entrar a https://share.streamlit.io, elegir **Create app** y seleccionar el repositorio.
3. En **Main file path** escribir `app.py` y pulsar **Deploy**.

## Usar tu propio archivo del modelo
Si prefieres el archivo original de la Fase 4, copia `modelo_final_DecisionTree.joblib` dentro de `modelo/` reemplazando el actual.
El modelo debe ser el Pipeline de la Fase 4 (preprocesamiento + Decision Tree) guardado con scikit-learn 1.9.1.

## Aviso
Prototipo académico. No debe usarse todavía para recomendar acciones a productores (conclusión de la Fase 5).
