"""Funciones de apoyo de la app: carga del modelo guardado y predicción.
Aquí NO se entrena nada: el modelo se lee desde modelo/modelo_final_DecisionTree.joblib.
"""
import json
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).parent


def _buscar(nombre, carpeta):
    """Busca el archivo en su carpeta y, si no está ahí, junto a app.py."""
    for ruta in (BASE / carpeta / nombre, BASE / nombre):
        if ruta.exists():
            return ruta
    return BASE / carpeta / nombre


RUTA_MODELO = _buscar("modelo_final_DecisionTree.joblib", "modelo")
RUTA_INFO = _buscar("modelo_info.json", "modelo")
RUTA_EJEMPLOS = _buscar("ejemplos_2025.csv", "datos")

NOMBRES = {
    "precipitacion_anual_mm": "la precipitación anual (mm)",
    "temperatura_media_C": "la temperatura media (°C)",
    "temperatura_max_C": "la temperatura máxima (°C)",
    "temperatura_min_C": "la temperatura mínima (°C)",
    "humedad_relativa_pct": "la humedad relativa (%)",
    "radiacion_solar_MJ_m2_dia": "la radiación solar (MJ/m² por día)",
    "prev_AreaSembrada": "el área sembrada del año anterior (ha)",
    "prev_produccio": "la producción del año anterior (t)",
    "prev_rendimiento": "el rendimiento del año anterior (t/ha)",
    "prev_pct_area_no_cosechada": "el % de área no cosechada del año anterior",
}


def cargar_modelo():
    """Lee el modelo ya entrenado y la información que acompaña al modelo."""
    modelo = joblib.load(RUTA_MODELO)
    info = json.loads(RUTA_INFO.read_text(encoding="utf-8"))
    return modelo, info


def cargar_ejemplos():
    return pd.read_csv(RUTA_EJEMPLOS, encoding="utf-8-sig")


def fmt(x, dec=1):
    """Número con coma decimal, como en el informe y la presentación."""
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def a_tabla(valores, features):
    return pd.DataFrame([valores])[features]


def predecir(modelo, info, df):
    """Devuelve el nivel de riesgo y la proporción de cada clase en el grupo final del árbol."""
    x = df[info["features"]]
    clases_modelo = list(modelo.classes_)
    pred = modelo.predict(x)
    proba = modelo.predict_proba(x)
    out = pd.DataFrame({"Prediccion": pred})
    for c in info["clases"]:
        out[f"Grupo_{c}"] = proba[:, clases_modelo.index(c)] if c in clases_modelo else 0.0
    return out


def ruta_de_decision(modelo, info, fila):
    """Preguntas que hizo el árbol para esta fila, escritas en lenguaje sencillo."""
    pre, arbol = modelo[:-1], modelo[-1]
    x = pre.transform(a_tabla(fila, info["features"]))
    nombres = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    t = arbol.tree_
    nodos = arbol.decision_path(x).indices
    pasos = []
    for n in nodos:
        if t.children_left[n] == t.children_right[n]:
            continue  # hoja
        var = nombres[t.feature[n]]
        umbral = float(t.threshold[n])
        valor = float(x[0, t.feature[n]])
        va_izq = valor <= umbral
        nombre = NOMBRES.get(var, var.replace("municipio_", "el municipio "))
        pasos.append({
            "pregunta": f"¿{nombre[0].upper() + nombre[1:]} es {fmt(umbral, 2)} o menos?",
            "valor": fmt(valor, 2),
            "respuesta": "Sí" if va_izq else "No",
        })
    return pasos


def fuera_de_rango(info, valores):
    """Avisos cuando un dato se sale de lo que el modelo vio al entrenar (2020-2024)."""
    avisos = []
    for c in info["numericas"]:
        r = info["rangos"][c]
        v = valores[c]
        if v < r["min"] or v > r["max"]:
            avisos.append(f"{NOMBRES[c][0].upper() + NOMBRES[c][1:]}: {fmt(v, 2)} está fuera del rango visto en el entrenamiento ({fmt(r['min'], 2)} a {fmt(r['max'], 2)}).")
    return avisos


def nivel_por_umbral(info, pct):
    u = info["umbrales_riesgo"]
    if pct <= u["bajo_medio"]:
        return "BAJO"
    return "MEDIO" if pct <= u["medio_alto"] else "ALTO"
