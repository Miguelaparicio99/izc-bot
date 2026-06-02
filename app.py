"""
app.py — Interfaz web con Streamlit para el estimador de riesgo IZC.
Ejecutar localmente: streamlit run app.py
"""

import joblib
import numpy as np
import streamlit as st
from pathlib import Path

from risk_table import RISK_TABLE, hu_to_category

# ── Configuración de la página ──────────────────────────────────────────────

st.set_page_config(
    page_title="Estimador de Riesgo IZC",
    page_icon="🦷",
    layout="centered",
)

# ── Carga del modelo ────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    path = Path("model/modelo_izc.joblib")
    if not path.exists():
        st.error("Modelo no encontrado. Ejecutar primero: python entrenar.py")
        st.stop()
    return joblib.load(path)

artifact = load_model()

# ── Mapeos ──────────────────────────────────────────────────────────────────

DENSITY_ORDINAL = artifact["density_ordinal_map"]
BIOTIPO_ORDINAL = artifact["biotipo_ordinal_map"]

EDAD_OPCIONES = {
    "≤ 15 años": 1,
    "16–20 años": 2,
    "21–30 años": 3,
    "> 30 años": 4,
}
SEXO_OPCIONES = {"Masculino": 0, "Femenino": 1}
BIOTIPO_OPCIONES = {"Braquifacial": 1, "Mesofacial": 0, "Dolicofacial": 3}
DENSITY_OPCIONES = {
    "D1 — ≥ 1250 HU (cortical densa)": "D1",
    "D2 — 850–1250 HU (cortical porosa)": "D2",
    "D3 — 350–850 HU (cortical delgada)": "D3",
    "D4 — < 350 HU (trabecular, sin cortical)": "D4",
}

# ── Función de predicción ────────────────────────────────────────────────────

def predict_4var(density_cat, edad_rango, sexo, biotipo_code):
    d_val = min(DENSITY_ORDINAL.get(density_cat, 3), 3)
    b_val = BIOTIPO_ORDINAL.get(biotipo_code, 2)
    model_info = artifact["model_4var"]
    features = model_info["features"]
    vals = {
        "densidad_ordinal": d_val,
        "edad_rango": edad_rango,
        "sexo": sexo,
        "biotipo_ordinal": b_val,
    }
    X = np.array([[vals[f] for f in features]])
    X_sc = model_info["scaler"].transform(X)
    return float(model_info["model"].predict_proba(X_sc)[0][1])

# ── Interfaz ────────────────────────────────────────────────────────────────

st.title("🦷 Estimador de Riesgo IZC")
st.caption("Mini-implantes Infracigomáticos — Postgrado de Ortodoncia, UDD (2022–2025)")

st.warning(
    "**Herramienta de apoyo clínico.** No reemplaza el criterio del especialista. "
    "Basado en n=38 implantes / 20 pacientes. Los intervalos de confianza son amplios "
    "por el tamaño muestral — eso es intencional y honesto.",
    icon="⚠️",
)

st.divider()

# ── Formulario ──────────────────────────────────────────────────────────────

st.subheader("Datos del paciente")

col1, col2 = st.columns(2)

with col1:
    density_label = st.selectbox(
        "Densidad ósea (CBCT)",
        options=list(DENSITY_OPCIONES.keys()),
        index=1,
        help="Clasificación según escala de Hounsfield en la zona infracigomática",
    )
    density_cat = DENSITY_OPCIONES[density_label]

    hu_exacto = st.number_input(
        "O ingresa el valor exacto en HU (opcional)",
        min_value=0, max_value=3000, value=0, step=10,
        help="Si ingresas un valor > 0, sobreescribe la selección de arriba",
    )
    if hu_exacto > 0:
        density_cat = hu_to_category(float(hu_exacto))
        st.info(f"HU {hu_exacto} → Categoría **{density_cat}**")

with col2:
    edad_label = st.selectbox("Edad del paciente", options=list(EDAD_OPCIONES.keys()), index=1)
    edad_rango = EDAD_OPCIONES[edad_label]

    sexo_label = st.selectbox("Sexo biológico", options=list(SEXO_OPCIONES.keys()))
    sexo = SEXO_OPCIONES[sexo_label]

    biotipo_label = st.selectbox(
        "Biotipo facial",
        options=list(BIOTIPO_OPCIONES.keys()),
        index=1,
        help="Determinado por análisis cefalométrico",
    )
    biotipo_code = BIOTIPO_OPCIONES[biotipo_label]

st.divider()

# ── Resultado ───────────────────────────────────────────────────────────────

calcular = st.button("🔍 Calcular riesgo", type="primary", use_container_width=True)

if calcular:
    w = RISK_TABLE.get(density_cat)

    # ── Estimado primario (Wilson) ───────────────────────────────────────────
    st.subheader("📊 Estimado principal — solo densidad ósea")
    st.caption("Más confiable. Basado directamente en los datos del estudio por categoría.")

    if w and w.n >= 3:
        color = {"BAJO": "green", "MEDIO": "orange", "ALTO": "red"}.get(w.risk_tier, "gray")
        tier_icon = w.tier_emoji

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Riesgo de falla", f"{w.p_failure:.1%}")
        col_b.metric("Éxito estimado", f"{w.p_success:.0%}")
        col_c.metric("Nivel de riesgo", f"{tier_icon} {w.risk_tier}")

        st.info(
            f"**IC 95% Wilson:** [{w.ci_low:.1%} – {w.ci_high:.1%}]  \n"
            f"Basado en **{w.n} implantes {density_cat}** del estudio "
            f"({w.failures} fallas observadas)."
        )

        if w.risk_tier == "ALTO":
            st.error("🔴 Riesgo ALTO — evaluar alternativas de anclaje o protocolo de carga diferida.")
        elif w.risk_tier == "MEDIO":
            st.warning("🟡 Riesgo MEDIO — considerar protocolo de carga conservador.")
        else:
            st.success("🟢 Riesgo BAJO — condición ósea favorable para IZC.")
    else:
        st.error(
            "⚫ **INDETERMINADO** — Solo 2 implantes D4 en el estudio base (ambos fallaron). "
            "No hay suficientes datos para un IC confiable."
        )

    st.divider()

    # ── Estimado ajustado (4 variables) ─────────────────────────────────────
    st.subheader("🔬 Estimado ajustado — 4 variables (exploratorio)")
    st.caption(
        "Incluye edad, sexo y biotipo. En el estudio (n=38), solo densidad ósea fue "
        "estadísticamente significativa. Usar con mayor precaución que el estimado principal."
    )

    p_falla = predict_4var(density_cat, edad_rango, sexo, biotipo_code)
    p_exito = 1 - p_falla
    tier_4 = "🟢 BAJO" if p_falla < 0.20 else "🟡 MEDIO" if p_falla < 0.35 else "🔴 ALTO"

    col_d, col_e, col_f = st.columns(3)
    col_d.metric("Riesgo ajustado", f"{p_falla:.1%}")
    col_e.metric("Éxito ajustado", f"{p_exito:.0%}")
    col_f.metric("Nivel", tier_4)

    st.warning(
        f"**Perfil evaluado:** {density_cat} · {edad_label} · {sexo_label} · {biotipo_label}  \n"
        "⚠️ AUC no validado con esta muestra (n=40, 11 eventos, 4 predictores). "
        "Resultado orientativo.",
        icon="🔬",
    )

    st.divider()

    # ── Pie ──────────────────────────────────────────────────────────────────
    st.caption(
        f"Modelo Tier {artifact.get('tier', 0)} · "
        f"Entrenado: {artifact.get('trained_at', '')[:10]} · "
        f"n={artifact.get('n_samples')} implantes · "
        "Estudio: UDD Postgrado Ortodoncia 2022–2025"
    )
