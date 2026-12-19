"""
Exporta el modelo final de la Fase 4 (Decision Tree) a un archivo .joblib
y guarda un JSON con la información que la app necesita mostrar.

Este script se ejecuta UNA VEZ, fuera de Streamlit. La app solo carga el
archivo ya guardado; nunca entrena.

Uso:  python exportar_modelo.py <carpeta_con_los_CSV_de_la_fase_4> <carpeta_de_salida>
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

entrada = Path(sys.argv[1])
salida = Path(sys.argv[2])
salida.mkdir(parents=True, exist_ok=True)

CATEGORICAS = ["municipio"]
NUMERICAS = [
    "precipitacion_anual_mm", "temperatura_media_C", "temperatura_max_C",
    "temperatura_min_C", "humedad_relativa_pct", "radiacion_solar_MJ_m2_dia",
    "prev_AreaSembrada", "prev_produccio", "prev_rendimiento", "prev_pct_area_no_cosechada",
]
FEATURES = CATEGORICAS + NUMERICAS
CLASES = ["BAJO", "MEDIO", "ALTO"]

train = pd.read_csv(entrada / "Dataset_Train_2020_2023.csv", encoding="utf-8-sig")
val = pd.read_csv(entrada / "Dataset_Validation_2024.csv", encoding="utf-8-sig")
test = pd.read_csv(entrada / "Dataset_Test_2025.csv", encoding="utf-8-sig")
final = pd.concat([train, val], ignore_index=True)  # 2020-2024, como en la fase 4

# Mismo preprocesamiento y mismos parámetros que el notebook de la fase 4
pre = ColumnTransformer([
    ("municipio", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
    ("numericas", "passthrough", NUMERICAS),
])
modelo = Pipeline([
    ("preprocesamiento", pre),
    ("modelo", DecisionTreeClassifier(random_state=42, max_depth=2, min_samples_leaf=1,
                                      criterion="gini", class_weight=None)),
])
modelo.fit(final[FEATURES], final["NivelRiesgo"])
joblib.dump(modelo, salida / "modelo_final_DecisionTree.joblib")

# ---- Comprobación contra lo entregado en la fase 4 (TEST 2025) ----
pred = modelo.predict(test[FEATURES])
ref = pd.read_csv(entrada / "predicciones_test_DecisionTree.csv", encoding="utf-8-sig")
coinciden = bool((ref["Prediccion"].values == pred).all())
p, r, f1, _ = precision_recall_fscore_support(test["NivelRiesgo"], pred, labels=CLASES, average="macro", zero_division=0)
met = {
    "accuracy": accuracy_score(test["NivelRiesgo"], pred),
    "balanced_accuracy": balanced_accuracy_score(test["NivelRiesgo"], pred),
    "precision_macro": p, "recall_macro": r, "f1_macro": f1,
}
print("Predicciones iguales a la fase 4:", coinciden)
print("Métricas TEST:", {k: round(v, 4) for k, v in met.items()})
assert coinciden, "El modelo exportado no reproduce las predicciones de la fase 4"

# ---- Información que muestra la app ----
resumen = json.load(open(entrada / "resumen_modelado.json", encoding="utf-8"))
alto = pd.read_csv(entrada / "metricas_clase_alto_test.csv")
shap = pd.read_csv(entrada / "shap_importancia_global_DecisionTree.csv")
q1 = float(train["pct_area_no_cosechada"].quantile(1 / 3))
q2 = float(train["pct_area_no_cosechada"].quantile(2 / 3))

rangos = {c: {"min": float(final[c].min()), "max": float(final[c].max()), "mediana": float(final[c].median())} for c in NUMERICAS}
info = {
    "features": FEATURES, "numericas": NUMERICAS, "clases": CLASES,
    "municipios": sorted(final["municipio"].unique().tolist()),
    "rangos": rangos,
    "umbrales_riesgo": {"bajo_medio": q1, "medio_alto": q2},
    "n_entrenamiento_final": int(len(final)),
    "metricas_test": resumen["metrics_test"],
    "metricas_validation": resumen["metrics_validation"],
    "metricas_train": resumen["metrics_train"],
    "metricas_alto": alto.to_dict(orient="records"),
    "matriz_confusion_test": confusion_matrix(test["NivelRiesgo"], pred, labels=CLASES).tolist(),
    "distribucion_test": resumen["test_class_distribution"],
    "distribucion_validation": resumen["validation_class_distribution"],
    "distribucion_train": resumen["train_class_distribution"],
    "shap": shap[shap["shap_importancia_media"] > 0][["variable", "shap_importancia_media"]].to_dict(orient="records"),
}
json.dump(info, open(salida / "modelo_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

ej = test[["municipio", "anho"] + NUMERICAS + ["pct_area_no_cosechada", "NivelRiesgo"]]
ej.to_csv(salida.parent / "datos" / "ejemplos_2025.csv", index=False, encoding="utf-8-sig")
print("Guardado en", salida)
