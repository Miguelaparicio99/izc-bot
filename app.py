"""
app.py — Chatbot web estilo Telegram para el estimador de riesgo IZC.
Ejecutar: streamlit run app.py
"""

import joblib
import numpy as np
import streamlit as st
from pathlib import Path

from risk_table import RISK_TABLE, hu_to_category

# ── Configuración ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Estimador de Riesgo IZC",
    page_icon="🦷",
    layout="centered",
)

# CSS para que los botones de opciones se parezcan a los de Telegram
st.markdown("""
<style>
div[data-testid="stHorizontalBlock"] button {
    border-radius: 18px;
    border: 1px solid #0088cc;
    color: #0088cc;
    background: white;
    font-size: 14px;
    padding: 6px 14px;
}
div[data-testid="stHorizontalBlock"] button:hover {
    background: #0088cc;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ── Carga del modelo ─────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    path = Path("model/modelo_izc.joblib")
    if not path.exists():
        st.error("Modelo no encontrado. Ejecutar primero: python entrenar.py")
        st.stop()
    return joblib.load(path)

artifact = load_model()

# ── Mapeos ───────────────────────────────────────────────────────────────────

DENSITY_OPCIONES = {
    "D1 — ≥1250 HU": "D1",
    "D2 — 850–1250 HU": "D2",
    "D3 — 350–850 HU": "D3",
    "D4 — <350 HU": "D4",
    "Ingresar HU exacto": "NUMERIC",
}
EDAD_OPCIONES    = {"≤15 años": 1, "16–20 años": 2, "21–30 años": 3, ">30 años": 4}
SEXO_OPCIONES    = {"♂ Masculino": 0, "♀ Femenino": 1}
BIOTIPO_OPCIONES = {"Braquifacial": 1, "Mesofacial": 0, "Dolicofacial": 3}

# ── Predicción ───────────────────────────────────────────────────────────────

def predict_4var(density_cat, edad_rango, sexo, biotipo_code):
    d_map = artifact["density_ordinal_map"]
    b_map = artifact["biotipo_ordinal_map"]
    info  = artifact["model_4var"]
    vals  = {
        "densidad_ordinal": min(d_map.get(density_cat, 3), 3),
        "edad_rango": edad_rango,
        "sexo": sexo,
        "biotipo_ordinal": b_map.get(biotipo_code, 2),
    }
    X    = np.array([[vals[f] for f in info["features"]]])
    X_sc = info["scaler"].transform(X)
    return float(info["model"].predict_proba(X_sc)[0][1])

# ── Resultado ────────────────────────────────────────────────────────────────

def build_result(a):
    w   = RISK_TABLE.get(a["density_cat"])
    p4  = predict_4var(a["density_cat"], a["edad_rango"], a["sexo"], a["biotipo_code"])
    t4  = "🟢 BAJO" if p4 < 0.20 else "🟡 MEDIO" if p4 < 0.35 else "🔴 ALTO"

    lines = [
        f"**Perfil:** {a['density_cat']} · {a['edad_label']} · {a['sexo_label']} · {a['biotipo_label']}",
        "",
        "---",
        "📊 **Estimado principal** *(densidad ósea)*",
    ]
    if w and w.n >= 3:
        lines += [
            f"Nivel: {w.tier_emoji} **{w.risk_tier}**",
        ]
    else:
        lines.append("⚫ **INDETERMINADO** — Solo 2 implantes D4 en el estudio. IC no confiable.")

    lines += [
        "",
        "---",
        "🔬 **Estimado ajustado** *(4 variables, exploratorio)*",
        f"Nivel: {t4}",
        "",
        "---",
        "⚠️ *Herramienta de apoyo clínico. No reemplaza el criterio del especialista.*",
    ]
    return "\n".join(lines)

# ── Helpers de sesión ─────────────────────────────────────────────────────────

def init():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "step" not in st.session_state:
        st.session_state.step = 0
    if "answers" not in st.session_state:
        st.session_state.answers = {}
    if "hu_mode" not in st.session_state:
        st.session_state.hu_mode = False

def bot(text):
    st.session_state.messages.append({"role": "assistant", "content": text})

def advance(step):
    st.session_state.step = step
    st.rerun()

# ── App ───────────────────────────────────────────────────────────────────────

init()

st.title("🦷 IZC — Estimador de Riesgo")
st.caption("Postgrado Ortodoncia UDD · 2022–2025")

# Mensaje inicial
if not st.session_state.messages:
    bot(
        "¡Hola! Soy el estimador de riesgo de falla de **mini-implantes IZC**.\n\n"
        "⚠️ *Herramienta de apoyo clínico. No reemplaza al especialista.*\n\n"
        "Te haré **4 preguntas** sobre el paciente.\n\n"
        "**1/4 — ¿Cuál es la densidad ósea en la zona IZC (CBCT)?**"
    )

# Mostrar historial
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🦷" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])

step = st.session_state.step

def row_buttons(opciones: dict, prefix: str, n_cols: int = 2) -> tuple:
    """Muestra botones en filas de n_cols. Retorna (label, val) si se clickeó, sino (None, None)."""
    items = list(opciones.items())
    for row_start in range(0, len(items), n_cols):
        row_items = items[row_start: row_start + n_cols]
        cols = st.columns(len(row_items))
        for col, (label, val) in zip(cols, row_items):
            if col.button(label, key=f"{prefix}_{row_start}_{label}", use_container_width=True):
                return label, val
    return None, None


# ── Paso 0: Densidad ──────────────────────────────────────────────────────────

if step == 0:
    if not st.session_state.hu_mode:
        label, val = row_buttons(DENSITY_OPCIONES, "d")
        if val == "NUMERIC":
            st.session_state.hu_mode = True
            st.rerun()
        elif val:
            st.session_state.answers["density_cat"] = val
            st.session_state.answers["density_label"] = label
            msg = f"✓ Densidad: **{val}**\n\n"
            if val == "D4":
                msg += "⚫ Solo 2 implantes D4 en el estudio — resultado muy incierto.\n\n"
            msg += "**2/4 — ¿Cuál es la edad del paciente?**"
            bot(msg)
            advance(1)
    else:
        hu_val = st.number_input("Ingresa el valor en HU:", min_value=0, max_value=3000, step=10)
        if st.button("Confirmar HU", type="primary"):
            cat = hu_to_category(float(hu_val))
            st.session_state.answers["density_cat"] = cat
            st.session_state.answers["density_label"] = f"{hu_val} HU → {cat}"
            st.session_state.hu_mode = False
            bot(f"✓ {hu_val} HU → Categoría **{cat}**\n\n**2/4 — ¿Cuál es la edad del paciente?**")
            advance(1)

# ── Paso 1: Edad ──────────────────────────────────────────────────────────────

elif step == 1:
    label, val = row_buttons(EDAD_OPCIONES, "e")
    if val:
        st.session_state.answers["edad_rango"] = val
        st.session_state.answers["edad_label"] = label
        bot(f"✓ Edad: **{label}**\n\n**3/4 — ¿Cuál es el sexo biológico del paciente?**")
        advance(2)

# ── Paso 2: Sexo ──────────────────────────────────────────────────────────────

elif step == 2:
    label, val = row_buttons(SEXO_OPCIONES, "s")
    if val is not None:
        st.session_state.answers["sexo"] = val
        st.session_state.answers["sexo_label"] = label
        bot(f"✓ Sexo: **{label}**\n\n**4/4 — ¿Cuál es el biotipo facial?** *(cefalométrico)*")
        advance(3)

# ── Paso 3: Biotipo ───────────────────────────────────────────────────────────

elif step == 3:
    label, val = row_buttons(BIOTIPO_OPCIONES, "b", n_cols=3)
    if val is not None:
        st.session_state.answers["biotipo_code"] = val
        st.session_state.answers["biotipo_label"] = label
        bot(build_result({**st.session_state.answers, "biotipo_code": val, "biotipo_label": label}))
        advance(4)

# ── Paso 4: Resultado — botón para reiniciar ──────────────────────────────────

elif step == 4:
    if st.button("🔄 Evaluar otro paciente", type="secondary", use_container_width=True):
        for key in ["messages", "step", "answers", "hu_mode"]:
            st.session_state.pop(key, None)
        st.rerun()
