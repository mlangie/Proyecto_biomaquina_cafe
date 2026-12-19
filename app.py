import base64
from pathlib import Path

import pandas as pd
import streamlit as st

import logica as L

BASE = Path(__file__).parent
VERDE, CAFE, DORADO, CREMA, LINEA, TEXTO, GRIS = "#2F4A2E", "#8B5E45", "#B78E4A", "#F4F1EA", "#D9D3C5", "#2B2B2B", "#5E5E5E"
COLOR_CLASE = {"BAJO": VERDE, "MEDIO": DORADO, "ALTO": CAFE}

st.set_page_config(page_title="Riesgo de pérdida de cosecha de café · Cauca", page_icon="☕", layout="wide")

st.markdown(f"""
<style>
h1, h2, h3 {{ font-family: Cambria, Georgia, 'Times New Roman', serif !important; color: {VERDE} !important; }}
.block-container {{ padding-top: 2rem; max-width: 1150px; }}
.tarjeta {{ background: {CREMA}; border: 1px solid {LINEA}; border-radius: 8px; padding: 18px 20px; height: 100%; }}
.tarjeta h4 {{ font-family: Cambria, Georgia, serif; color: {VERDE}; margin: 0 0 6px 0; font-size: 1.05rem; }}
.tarjeta p {{ margin: 0; color: {GRIS}; font-size: 0.93rem; line-height: 1.45; }}
.numero {{ font-family: Cambria, Georgia, serif; font-size: 2rem; font-weight: 700; line-height: 1.1; }}
.etiqueta {{ display: inline-block; color: #fff; font-weight: 700; font-size: 0.8rem; padding: 3px 12px; border-radius: 6px; letter-spacing: .04em; }}
.nota {{ background: {CREMA}; border: 1px solid {DORADO}; border-radius: 8px; padding: 14px 18px; font-size: 0.95rem; }}
.nota-cafe {{ background: {CREMA}; border: 1px solid {CAFE}; border-radius: 8px; padding: 14px 18px; font-size: 0.95rem; }}
.resultado {{ border-radius: 10px; padding: 22px 26px; color: #fff; }}
.resultado .nivel {{ font-family: Cambria, Georgia, serif; font-size: 2.6rem; font-weight: 700; line-height: 1.1; }}
.barra {{ background: #E8E3D6; border-radius: 5px; height: 14px; overflow: hidden; }}
.barra > div {{ height: 100%; }}
.pie {{ color: {GRIS}; font-size: 0.8rem; }}
section[data-testid="stSidebar"] {{ background: {CREMA}; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando el modelo guardado…")
def modelo_y_datos():
    modelo, info = L.cargar_modelo()
    return modelo, info


@st.cache_data
def ejemplos():
    return L.cargar_ejemplos()


def tarjeta(titulo, texto):
    return f'<div class="tarjeta"><h4>{titulo}</h4><p>{texto}</p></div>'


def cifra(valor, texto, color=VERDE):
    return f'<div class="tarjeta"><div class="numero" style="color:{color}">{valor}</div><p>{texto}</p></div>'


def etiqueta(nivel):
    return f'<span class="etiqueta" style="background:{COLOR_CLASE[nivel]}">{nivel}</span>'


def barra(nivel, p):
    return (f'<div style="margin:6px 0"><div style="display:flex;justify-content:space-between;font-size:.9rem">'
            f'<span>{etiqueta(nivel)}</span><span>{L.fmt(p * 100, 1)} %</span></div>'
            f'<div class="barra"><div style="width:{p * 100:.1f}%;background:{COLOR_CLASE[nivel]}"></div></div></div>')


def aviso_prototipo():
    st.markdown('<div class="nota-cafe"><b>Prototipo académico.</b> Esta aplicación muestra cómo se usaría el modelo de la Fase 4. '
                'No debe usarse todavía para recomendar acciones a productores (ver la sección «Límites y uso responsable»).</div>',
                unsafe_allow_html=True)


modelo, info = modelo_y_datos()
FEATURES, NUMERICAS = info["features"], info["numericas"]

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.image(str(BASE / "assets" / "logo.png"))
    st.markdown("### Fase 6 · Despliegue")
    seccion = st.radio("Secciones", ["Inicio", "Predicción individual", "Predicción por lote",
                                     "Resultados del modelo", "Cómo decide el árbol", "Límites y uso responsable"],
                       label_visibility="collapsed")
    st.markdown("---")
    st.markdown('<p class="pie">Modelo: Decision Tree · entrenado con 2020-2024 (168 registros).<br>'
                'La app solo carga el modelo guardado; no lo entrena.</p>', unsafe_allow_html=True)
    st.markdown('<p class="pie">Angie María Montilla López<br>Universidad del Cauca<br>Aprendizaje de Máquina en Bioinformática · 2026-2</p>',
                unsafe_allow_html=True)

# ------------------------------------------------------------------ Inicio
if seccion == "Inicio":
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("# Estimación del riesgo de pérdida de cosecha de café en municipios del Cauca")
        st.markdown("Esta aplicación usa el modelo que se construyó en las fases anteriores de CRISP-DM. "
                    "A partir del clima del año y de la información productiva del año anterior, el modelo indica si un municipio "
                    "queda en riesgo **BAJO**, **MEDIO** o **ALTO** de perder parte de su cosecha.")
        st.markdown("El riesgo se mide con el porcentaje de área sembrada que no llegó a cosecharse.")
    with c2:
        st.image(str(BASE / "assets" / "cover.png"))
    st.markdown("&nbsp;", unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.markdown(cifra("34", "municipios cafeteros del Cauca"), unsafe_allow_html=True)
    b.markdown(cifra("202", "registros municipio-año (2020-2025)"), unsafe_allow_html=True)
    c.markdown(cifra("11", "variables de entrada", CAFE), unsafe_allow_html=True)
    d.markdown(cifra("30 de 32", "casos ALTO detectados en 2025", CAFE), unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    st.markdown("### Qué puedes hacer aquí")
    x, y, z = st.columns(3)
    x.markdown(tarjeta("Predicción individual", "Escribe los datos de un municipio y obtén el nivel de riesgo con una explicación paso a paso."), unsafe_allow_html=True)
    y.markdown(tarjeta("Predicción por lote", "Sube un archivo CSV con varios municipios y descarga los resultados."), unsafe_allow_html=True)
    z.markdown(tarjeta("Resultados y límites", "Consulta las métricas de la Fase 4 y de la Fase 5, cómo decide el árbol y qué no se debe esperar del modelo."), unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    aviso_prototipo()

# ------------------------------------------------------------------ Predicción individual
elif seccion == "Predicción individual":
    st.markdown("# Predicción individual")
    st.markdown("Escribe los datos de un municipio, o carga un ejemplo real de 2025, y pulsa **Calcular riesgo**. "
                "El modelo guardado hace la predicción.")
    ej = ejemplos()
    r = info["rangos"]
    claves = ["municipio"] + NUMERICAS

    def poner_valores(fila):
        for k in claves:
            st.session_state["in_" + k] = fila[k] if k == "municipio" else float(fila[k])

    if "in_municipio" not in st.session_state:
        poner_valores(ej.iloc[0])

    def cargar_ejemplo():
        eleccion = st.session_state["ejemplo"]
        if eleccion != "Escribir los datos a mano":
            poner_valores(ej[ej["municipio"] == eleccion.split(" · ")[0]].iloc[0])

    st.selectbox("Ejemplo real de 2025", ["Escribir los datos a mano"] + [f"{m} · 2025" for m in ej["municipio"]],
                 key="ejemplo", on_change=cargar_ejemplo,
                 help="Al elegir un municipio se llenan los datos con los valores reales de 2025.")

    st.selectbox("Municipio", info["municipios"], key="in_municipio")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("#### Clima del año")
        st.number_input("Precipitación anual (mm)", min_value=0.0, max_value=6000.0, step=10.0, key="in_precipitacion_anual_mm")
        st.number_input("Temperatura media (°C)", min_value=-5.0, max_value=45.0, step=0.1, key="in_temperatura_media_C")
        st.number_input("Temperatura máxima (°C)", min_value=-5.0, max_value=50.0, step=0.1, key="in_temperatura_max_C")
        st.number_input("Temperatura mínima (°C)", min_value=-10.0, max_value=40.0, step=0.1, key="in_temperatura_min_C")
        st.number_input("Humedad relativa (%)", min_value=0.0, max_value=100.0, step=0.1, key="in_humedad_relativa_pct")
        st.number_input("Radiación solar (MJ/m² por día)", min_value=0.0, max_value=40.0, step=0.1, key="in_radiacion_solar_MJ_m2_dia")
    with col2:
        st.markdown("#### Año anterior")
        st.number_input("Área sembrada (ha)", min_value=0.0, max_value=50000.0, step=10.0, key="in_prev_AreaSembrada")
        st.number_input("Producción (t)", min_value=0.0, max_value=50000.0, step=10.0, key="in_prev_produccio")
        st.number_input("Rendimiento (t/ha)", min_value=0.0, max_value=10.0, step=0.01, key="in_prev_rendimiento")
        st.number_input("Área no cosechada (%)", min_value=0.0, max_value=100.0, step=0.1, key="in_prev_pct_area_no_cosechada",
                        help="Porcentaje del área sembrada que no se cosechó el año anterior. Es la variable que más pesa en el modelo.")
        st.markdown('<div class="nota">Los datos del año anterior son los de producción de ese municipio. '
                    'El clima es el del año que se quiere estimar.</div>', unsafe_allow_html=True)

    valores = {k: st.session_state["in_" + k] for k in claves}
    if st.button("Calcular riesgo", type="primary"):
        tabla = L.a_tabla(valores, FEATURES)
        res = L.predecir(modelo, info, tabla).iloc[0]
        nivel = res["Prediccion"]
        st.markdown("&nbsp;", unsafe_allow_html=True)
        izq, der = st.columns([2, 3], gap="large")
        with izq:
            st.markdown(f'<div class="resultado" style="background:{COLOR_CLASE[nivel]}"><div>Nivel de riesgo estimado</div>'
                        f'<div class="nivel">{nivel}</div><div style="margin-top:6px;font-size:.9rem">{valores["municipio"]}</div></div>',
                        unsafe_allow_html=True)
            fila_real = ej[(ej["municipio"] == valores["municipio"])]
            if st.session_state.get("ejemplo", "").startswith(valores["municipio"]) and len(fila_real) == 1:
                fr = fila_real.iloc[0]
                if all(abs(float(fr[k]) - float(valores[k])) < 1e-6 for k in NUMERICAS):
                    st.markdown(f'<p style="margin-top:10px">Nivel real en 2025: {etiqueta(fr["NivelRiesgo"])} '
                                f'({L.fmt(fr["pct_area_no_cosechada"], 1)} % del área sin cosechar)</p>', unsafe_allow_html=True)
        with der:
            st.markdown("**Grupo del árbol al que llegó el dato**")
            st.markdown("Proporción de registros de entrenamiento (2020-2024) que llegaron a ese mismo grupo, por nivel de riesgo:")
            st.markdown("".join(barra(c, float(res[f"Grupo_{c}"])) for c in info["clases"]), unsafe_allow_html=True)
            st.markdown('<p class="pie">Esto no es una probabilidad de acierto: solo muestra cómo se repartían los casos de entrenamiento en ese grupo.</p>',
                        unsafe_allow_html=True)
        st.markdown("### Cómo llegó el modelo a este resultado")
        for i, p in enumerate(L.ruta_de_decision(modelo, info, valores), 1):
            st.markdown(f"**{i}.** {p['pregunta']} Valor ingresado: {p['valor']} → **{p['respuesta']}**")
        for a in L.fuera_de_rango(info, valores):
            st.warning(a)
        st.markdown("&nbsp;", unsafe_allow_html=True)
        aviso_prototipo()

# ------------------------------------------------------------------ Predicción por lote
elif seccion == "Predicción por lote":
    st.markdown("# Predicción por lote")
    st.markdown("Sube un archivo CSV con una fila por municipio. El modelo guardado predice todas las filas y puedes descargar el resultado.")
    cols_req = FEATURES
    plantilla = ejemplos()[cols_req].head(3)
    st.markdown("**Columnas necesarias:** " + ", ".join(f"`{c}`" for c in cols_req))
    st.download_button("Descargar plantilla de ejemplo (CSV)", plantilla.to_csv(index=False).encode("utf-8-sig"),
                       "plantilla_prediccion.csv", "text/csv")
    archivo = st.file_uploader("Archivo CSV", type=["csv"])
    usar_ej = st.checkbox("Usar los 34 registros reales de 2025 (ejemplo)")
    datos = None
    if archivo is not None:
        try:
            datos = pd.read_csv(archivo, encoding="utf-8-sig")
        except Exception:
            st.error("No se pudo leer el archivo. Revisa que sea un CSV separado por comas.")
    elif usar_ej:
        datos = ejemplos().copy()
    if datos is not None:
        faltan = [c for c in cols_req if c not in datos.columns]
        if faltan:
            st.error("Faltan estas columnas: " + ", ".join(faltan))
        else:
            for c in NUMERICAS:
                datos[c] = pd.to_numeric(datos[c], errors="coerce")
            malas = datos[cols_req].isna().any(axis=1)
            if malas.any():
                st.warning(f"Se omitieron {int(malas.sum())} filas con datos vacíos o que no son números.")
            desconocidos = sorted(set(datos["municipio"]) - set(info["municipios"]))
            if desconocidos:
                st.warning("Municipios que el modelo no conoce (se procesan sin información de municipio): " + ", ".join(map(str, desconocidos)))
            datos = datos[~malas].reset_index(drop=True)
            if datos.empty:
                st.error("No quedaron filas para predecir.")
            else:
                res = L.predecir(modelo, info, datos)
                salida = pd.concat([datos, res], axis=1)
                st.markdown(f"### Resultado: {len(salida)} filas")
                resumen = salida["Prediccion"].value_counts().reindex(info["clases"]).fillna(0).astype(int)
                k1, k2, k3 = st.columns(3)
                for kcol, c in zip((k1, k2, k3), info["clases"]):
                    kcol.markdown(cifra(str(resumen[c]), f"filas con riesgo {c}", COLOR_CLASE[c]), unsafe_allow_html=True)
                mostrar = salida.copy()
                for c in info["clases"]:
                    mostrar[f"Grupo_{c}"] = (mostrar[f"Grupo_{c}"] * 100).round(1)
                st.dataframe(mostrar, hide_index=True)
                st.download_button("Descargar resultados (CSV)", salida.to_csv(index=False).encode("utf-8-sig"),
                                   "predicciones.csv", "text/csv", type="primary")
                if "NivelRiesgo" in salida.columns:
                    st.markdown("### Comparación con el nivel real")
                    cmp = pd.crosstab(salida["NivelRiesgo"], salida["Prediccion"]).reindex(index=info["clases"], columns=info["clases"], fill_value=0)
                    cmp.index.name, cmp.columns.name = "Nivel real", "Predicho"
                    st.table(cmp)
                    acierto = (salida["NivelRiesgo"] == salida["Prediccion"]).mean()
                    st.markdown(f"Aciertos: {L.fmt(acierto * 100, 1)} %. "
                                "Recuerda que en 2025 casi todos los casos son ALTO, así que este porcentaje por sí solo puede dar una idea equivocada.")
    st.markdown("&nbsp;", unsafe_allow_html=True)
    aviso_prototipo()

# ------------------------------------------------------------------ Resultados
elif seccion == "Resultados del modelo":
    st.markdown("# Resultados del modelo")
    st.markdown("Resultados de las fases 4 y 5. La evaluación final se hizo con los datos de 2025, que no se usaron para ajustar el modelo.")
    mt = pd.DataFrame(info["metricas_test"])
    st.markdown("### Métricas en TEST 2025")
    tabla = mt.copy()
    for c in tabla.columns[1:]:
        tabla[c] = tabla[c].map(lambda v: L.fmt(v, 3))
    st.table(tabla.set_index("Modelo"))
    graf = mt.set_index("Modelo")[["Accuracy", "Balanced Accuracy", "F1 macro"]]
    st.bar_chart(graf, color=[VERDE, DORADO, CAFE], height=330)
    st.markdown('<div class="nota">La referencia que siempre responde ALTO tiene la accuracy más alta (0,941) porque 32 de los 34 casos de 2025 son ALTO, '
                'pero no reconoce ningún BAJO ni MEDIO. Por eso se miran también la Balanced accuracy y el F1 macro.</div>', unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    izq, der = st.columns(2, gap="large")
    with izq:
        st.markdown("### Detección del riesgo ALTO")
        alto = pd.DataFrame(info["metricas_alto"])
        for c in alto.columns[1:]:
            alto[c] = alto[c].map(lambda v: L.fmt(v, 3))
        st.table(alto.set_index("Modelo"))
        st.markdown("El Decision Tree encontró 30 de los 32 casos ALTO de 2025 y no marcó como ALTO ningún caso de otra clase.")
    with der:
        st.markdown("### Matriz de confusión (Decision Tree, 2025)")
        cm = pd.DataFrame(info["matriz_confusion_test"], index=[f"Real {c}" for c in info["clases"]],
                          columns=[f"Predicho {c}" for c in info["clases"]])
        st.table(cm)
        st.markdown("Las filas son el nivel real y las columnas lo que predijo el modelo. En 2025 solo hay un caso BAJO y uno MEDIO.")
    st.markdown("### F1 macro por conjunto")
    def f1_de(clave, nombre):
        return next(m["F1 macro"] for m in info[clave] if m["Modelo"] == nombre)
    claves_f1 = ("metricas_train", "metricas_validation", "metricas_test")
    f1 = pd.DataFrame({n: [f1_de(k, n) for k in claves_f1] for n in ("Decision Tree", "Random Forest")},
                      index=["TRAIN 2020-2023", "VALIDATION 2024", "TEST 2025"])
    st.bar_chart(f1, color=[VERDE, CAFE], height=300)
    st.markdown("El Random Forest casi memoriza el entrenamiento (0,970) y baja a 0,317 en 2024: se ajustó demasiado a los datos que ya conocía. "
                "Por eso el Decision Tree es el modelo principal del prototipo.")
    st.markdown("### Variables que más pesan (SHAP)")
    sh = pd.DataFrame(info["shap"])
    sh["Variable"] = sh["variable"].map(lambda v: {"num__prev_pct_area_no_cosechada": "% no cosechado, año anterior",
                                                   "num__radiacion_solar_MJ_m2_dia": "Radiación solar"}.get(v, v))
    st.bar_chart(sh.set_index("Variable")[["shap_importancia_media"]].rename(columns={"shap_importancia_media": "Impacto medio"}), color=[VERDE], horizontal=True, height=200)
    st.markdown("SHAP muestra qué variables usa el modelo; no demuestra que sean la causa de una pérdida de cosecha.")

# ------------------------------------------------------------------ Cómo decide
elif seccion == "Cómo decide el árbol":
    st.markdown("# Cómo decide el árbol")
    st.markdown("El Decision Tree hace preguntas en orden. Cada respuesta lo lleva a un grupo, y el grupo da el nivel de riesgo.")
    st.image(str(BASE / "assets" / "arbol_decision.png"), caption="Árbol final, entrenado con 2020-2024 (figura de la Fase 4).")
    st.markdown("### En palabras simples")
    st.markdown("""
- Primero pregunta si el porcentaje de área no cosechada del año anterior fue **11,2 % o menos**.
- Si la respuesta es sí, predice **BAJO**. Si es no, mira la radiación solar, pero en los dos casos termina prediciendo **ALTO**.
- En la práctica: si el año anterior el municipio dejó sin cosechar 11,2 % o menos, predice BAJO; si dejó más, predice ALTO.
- Ese 11,2 % coincide con el límite entre BAJO y MEDIO de la Fase 3. El árbol aprendió, sobre todo, que el riesgo de un año se parece al del año anterior.
- Ninguno de sus grupos finales termina en MEDIO, así que **este árbol no puede predecir MEDIO**.
""")
    u = info["umbrales_riesgo"]
    st.markdown("### Cómo se definieron los niveles de riesgo (Fase 3)")
    st.table(pd.DataFrame({"Nivel": ["BAJO", "MEDIO", "ALTO"],
                           "% de área no cosechada": [f"{L.fmt(u['bajo_medio'], 1)} % o menos",
                                                      f"más de {L.fmt(u['bajo_medio'], 1)} % y hasta {L.fmt(u['medio_alto'], 1)} %",
                                                      f"más de {L.fmt(u['medio_alto'], 1)} %"]}).set_index("Nivel"))
    st.markdown("Los límites son los terciles de 2020-2023 y no se recalcularon con 2024 ni 2025.")

# ------------------------------------------------------------------ Límites
else:
    st.markdown("# Límites y uso responsable")
    aviso_prototipo()
    st.markdown("&nbsp;", unsafe_allow_html=True)
    st.markdown("### Qué dice la evaluación (Fase 5)")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(tarjeta("Lo que funcionó", "Fuentes públicas, preparación reproducible, separación temporal de los datos y comparación con una referencia básica. "
                            "El árbol detectó 30 de 32 casos ALTO en 2025 y es fácil de explicar."), unsafe_allow_html=True)
    with b:
        st.markdown(tarjeta("Lo que debe mejorar", "Pocos registros de prueba, clases desbalanceadas, caída en validación 2024 y revisión de registros extremos."), unsafe_allow_html=True)
    st.markdown("### Límites a tener en cuenta")
    st.markdown("""
- **No reconoce la clase MEDIO.** En 2025 solo había un caso BAJO y uno MEDIO, así que no hay evidencia suficiente sobre esas dos clases.
- **El desempeño en 2024 fue bajo** para los dos modelos. El cambio entre años dificulta que el modelo funcione bien con datos nuevos.
- **El indicador es indirecto.** Es el área sembrada que no llegó a cosecharse; no es una pérdida económica ni un diagnóstico de una finca.
- **El clima es aproximado.** Los datos de NASA POWER se consultaron por coordenadas municipales y no son mediciones de cada finca.
- **Un caso por revisar.** Santa Rosa tiene registros con área cosechada igual a cero y 79,49 % no cosechado en 2025; falta verificarlo con la fuente agrícola.
- **Las probabilidades de la app no son de acierto.** Solo muestran cómo se repartían los casos de entrenamiento en el grupo del árbol.
""")
    st.markdown("### Decisión sobre el despliegue")
    st.markdown('<div class="nota">Continuar únicamente con un prototipo académico y regresar a las fases de datos y preparación antes de un despliegue real. '
                'Desplegarlo para orientar decisiones de productores podría generar interpretaciones equivocadas.</div>', unsafe_allow_html=True)
    st.markdown("### Fuentes de datos")
    st.markdown("EVA - Base Agrícola 2019-2025 · NASA POWER Monthly and Annual API (https://power.larc.nasa.gov/docs/services/api/temporal/monthly/).")
