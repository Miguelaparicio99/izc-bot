"""
bot.py — Chatbot Telegram para estimación de riesgo de falla de IZC.

Arquitectura:
  • Carga model/modelo_izc.joblib al iniciar (generado por entrenar.py).
  • Hace 4 preguntas al clínico (densidad, edad, sexo, biotipo).
  • Devuelve estimado primario (Wilson) + estimado ajustado (4 variables).
  • No persiste NINGÚN dato del paciente.

Ejecutar:
  TELEGRAM_TOKEN=xxx python bot.py

Deploy con webhook:
  TELEGRAM_TOKEN=xxx WEBHOOK_URL=https://tu-app.example.com/webhook python bot.py
"""

import logging
import os
from pathlib import Path
from textwrap import dedent

from dotenv import load_dotenv
load_dotenv()  # carga el .env automáticamente

import joblib
import numpy as np
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

from risk_table import RISK_TABLE, hu_to_category

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── Configuración ───────────────────────────────────────────────────────────
MODEL_PATH = Path("model/modelo_izc.joblib")
TELEGRAM_TOKEN: str = os.environ["TELEGRAM_TOKEN"]  # KeyError si no está → fallo rápido
WEBHOOK_URL: str = os.getenv("WEBHOOK_URL", "")

# ── Estados de la conversación ──────────────────────────────────────────────
(
    ASK_DENSITY,
    ASK_HU_NUMERIC,
    ASK_D4_CONFIRM,
    ASK_EDAD,
    ASK_SEXO,
    ASK_BIOTIPO,
    SHOW_RESULT,
) = range(7)

# ── Clave del contexto para guardar respuestas temporales ───────────────────
_CTX = "izc_session"


# ── Carga del modelo ────────────────────────────────────────────────────────

def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo no encontrado: {MODEL_PATH}\n"
            "Ejecutar primero: python entrenar.py"
        )
    artifact = joblib.load(MODEL_PATH)
    logger.info(
        "Modelo cargado. Tier=%s, entrenado=%s, n=%s",
        artifact.get("tier"),
        artifact.get("trained_at", "?")[:10],
        artifact.get("n_samples"),
    )
    return artifact


ARTIFACT: dict = {}  # se llena en main()


# ── Helpers de predicción ───────────────────────────────────────────────────

def predict_4var(density_cat: str, edad_rango: int, sexo: int, biotipo_code: int) -> float:
    """
    Devuelve probabilidad de FALLA según el modelo de 4 variables.
    Usa DENSITY_ORDINAL_MAP del artefacto para mapear D4→3 si aplica.
    """
    d_map = ARTIFACT["density_ordinal_map"]
    b_map = ARTIFACT["biotipo_ordinal_map"]
    density_val = min(d_map.get(density_cat, 3), 3)  # D4 → 3
    biotipo_val = b_map.get(biotipo_code, 2)

    model_info = ARTIFACT["model_4var"]
    scaler = model_info["scaler"]
    model = model_info["model"]
    features_order = model_info["features"]  # ["densidad_ordinal","edad_rango","sexo","biotipo_ordinal"]

    vals = {
        "densidad_ordinal": density_val,
        "edad_rango": edad_rango,
        "sexo": sexo,
        "biotipo_ordinal": biotipo_val,
    }
    X = np.array([[vals[f] for f in features_order]])
    X_sc = scaler.transform(X)
    return float(model.predict_proba(X_sc)[0][1])


def build_result_message(session: dict) -> str:
    """Construye el mensaje final en HTML (evita problemas de escape en MarkdownV2)."""
    density_cat: str = session["density_cat"]
    edad_rango: int = session["edad_rango"]
    sexo: int = session["sexo"]
    biotipo_code: int = session["biotipo_code"]

    edad_labels = {1: "≤ 15 años", 2: "16–20 años", 3: "21–30 años", 4: "> 30 años"}
    sexo_labels = {0: "Masculino", 1: "Femenino"}
    biotipo_labels = {0: "Mesofacial", 1: "Braquifacial", 3: "Dolicofacial"}
    density_range = {
        "D1": "≥ 1250 HU", "D2": "850–1250 HU",
        "D3": "350–850 HU", "D4": "< 350 HU",
    }

    # Estimado primario (Wilson)
    w = RISK_TABLE.get(density_cat)
    if w and w.n >= 3:
        primary = (
            f"📊 <b>Estimado principal</b> (solo densidad ósea)\n"
            f"Categoría: <b>{density_cat}</b> ({density_range.get(density_cat, '')})\n"
            f"Riesgo de falla: <b>{w.p_failure:.1%}</b>\n"
            f"IC 95% Wilson: [{w.ci_low:.1%} – {w.ci_high:.1%}]\n"
            f"Nivel: {w.tier_emoji} <b>{w.risk_tier}</b>\n"
            f"Éxito estimado: ~{w.p_success:.0%}\n"
            f"<i>Basado en {w.n} implantes {density_cat} del estudio</i>"
        )
    else:
        primary = (
            "📊 <b>Estimado principal</b>\n"
            "⚫ <b>INDETERMINADO</b> — Solo 2 implantes D4 en el estudio.\n"
            "<i>No hay suficientes datos para un IC confiable.</i>"
        )

    # Estimado ajustado (4 variables)
    p_falla_4var = predict_4var(density_cat, edad_rango, sexo, biotipo_code)
    p_exito_4var = 1 - p_falla_4var
    tier_4var = (
        "🟢 BAJO" if p_falla_4var < 0.20
        else "🟡 MEDIO" if p_falla_4var < 0.35
        else "🔴 ALTO"
    )

    adjusted = (
        f"🔬 <b>Estimado ajustado</b> (4 variables, exploratorio)\n"
        f"Probabilidad de falla ajustada: <b>{p_falla_4var:.1%}</b>\n"
        f"Nivel: {tier_4var}\n"
        f"Éxito estimado ajustado: ~{p_exito_4var:.0%}\n"
        f"⚠️ <i>Incluye edad, sexo y biotipo. En el estudio (n=38), solo "
        f"densidad ósea fue estadísticamente significativa. Usar "
        f"con mayor precaución que el estimado principal.</i>"
    )

    caso = (
        f"<b>Perfil:</b> {density_cat} · "
        f"{edad_labels.get(edad_rango, '?')} · "
        f"{sexo_labels.get(sexo, '?')} · "
        f"{biotipo_labels.get(biotipo_code, '?')}"
    )

    disclaimer = (
        "⚠️ <b>AVISO CLÍNICO</b>\n"
        "Herramienta de apoyo. No reemplaza el criterio del especialista.\n"
        f"Estudio: n=38 implantes / 20 pacientes (UDD, 2022–2025).\n"
        f"<i>Versión: Tier {ARTIFACT.get('tier', 0)}</i>"
    )

    return "\n\n".join(["🦷 <b>ESTIMACIÓN DE RIESGO IZC</b>", caso, primary, adjusted, disclaimer])


# ── Teclados ────────────────────────────────────────────────────────────────

def keyboard_density() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("D1 — ≥ 1250 HU  🟢", callback_data="density:D1")],
        [InlineKeyboardButton("D2 — 850–1250 HU 🟢", callback_data="density:D2")],
        [InlineKeyboardButton("D3 — 350–850 HU  🔴", callback_data="density:D3")],
        [InlineKeyboardButton("D4 — < 350 HU   ⚫", callback_data="density:D4")],
        [InlineKeyboardButton("Ingresar HU exacto...", callback_data="density:NUMERIC")],
    ])


def keyboard_edad() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("≤ 15 años", callback_data="edad:1"),
         InlineKeyboardButton("16–20 años", callback_data="edad:2")],
        [InlineKeyboardButton("21–30 años", callback_data="edad:3"),
         InlineKeyboardButton("> 30 años", callback_data="edad:4")],
    ])


def keyboard_sexo() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("♂ Masculino", callback_data="sexo:0"),
         InlineKeyboardButton("♀ Femenino", callback_data="sexo:1")],
    ])


def keyboard_biotipo() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("Braquifacial", callback_data="biotipo:1")],
        [InlineKeyboardButton("Mesofacial", callback_data="biotipo:0")],
        [InlineKeyboardButton("Dolicofacial", callback_data="biotipo:3")],
    ])


def keyboard_d4_confirm() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("Continuar con precaución ⚠️", callback_data="d4:continue")],
        [InlineKeyboardButton("Cancelar", callback_data="d4:cancel")],
    ])


def keyboard_new_case() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🔄 Evaluar otro caso", callback_data="restart")],
    ])


# ── Handlers ────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    ctx.user_data[_CTX] = {}
    await update.message.reply_text(
        "🦷 <b>Estimador de Riesgo IZC</b>\n\n"
        "Estima la probabilidad de falla de mini-implantes infracigomáticos (IZC) "
        "basado en características del paciente.\n\n"
        "⚠️ <b>Esta herramienta es de apoyo clínico. No reemplaza el criterio del "
        "especialista.</b> Los resultados son orientativos y se basan en n=38 implantes.\n\n"
        "Voy a hacerte <b>4 preguntas</b> sobre el paciente.",
        parse_mode=ParseMode.HTML,
    )
    await update.message.reply_text(
        "1/4 — ¿Cuál es la <b>densidad ósea</b> en la zona IZC según CBCT?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard_density(),
    )
    return ASK_DENSITY


async def cmd_cancelar(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    ctx.user_data.pop(_CTX, None)
    await update.message.reply_text(
        "Consulta cancelada. Escribe /start para comenzar de nuevo."
    )
    return ConversationHandler.END


async def cmd_ayuda(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "📖 <b>Guía rápida</b>\n\n"
        "<b>Categorías de densidad ósea (escala Hounsfield):</b>\n"
        "• <b>D1</b> (≥ 1250 HU): Cortical densa\n"
        "• <b>D2</b> (850–1250 HU): Cortical porosa, trabéculas gruesas\n"
        "• <b>D3</b> (350–850 HU): Cortical delgada, trabéculas finas\n"
        "• <b>D4</b> (&lt; 350 HU): Trabecular sin cortical — datos insuficientes\n\n"
        "<b>Cómo leer el resultado:</b>\n"
        "🟢 BAJO: falla estimada &lt; 20%\n"
        "🟡 MEDIO: falla estimada 20–35%\n"
        "🔴 ALTO: falla estimada &gt; 35%\n\n"
        "<b>Estimado principal</b> (tabla Wilson): basado en los datos del estudio por categoría.\n"
        "<b>Estimado ajustado</b> (4 variables): incluye edad, sexo y biotipo. Exploratorio.\n\n"
        "<b>IC 95%</b>: rango plausible de la probabilidad real dado el tamaño muestral (n=38).",
        parse_mode=ParseMode.HTML,
    )


async def cb_density(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()

    if query.data == "restart":
        ctx.user_data[_CTX] = {}
        await query.edit_message_text(
            "1/4 — ¿Cuál es la <b>densidad ósea</b> en la zona IZC según CBCT?",
            parse_mode=ParseMode.HTML,
            reply_markup=keyboard_density(),
        )
        return ASK_DENSITY

    choice = query.data.split(":")[1]

    if choice == "NUMERIC":
        await query.edit_message_text(
            "Ingresa el valor numérico de densidad ósea en <b>unidades Hounsfield (HU)</b>.\n"
            "<i>Ejemplo: 950</i>",
            parse_mode=ParseMode.HTML,
        )
        return ASK_HU_NUMERIC

    if choice == "D4":
        ctx.user_data[_CTX]["density_cat"] = "D4"
        await query.edit_message_text(
            "⚫ <b>D4 — Datos insuficientes</b>\n\n"
            "En el estudio base solo hay 2 implantes D4 (ambos fallaron).\n"
            "Un estimado con n=2 no tiene validez estadística.\n\n"
            "¿Deseas continuar de todas formas?",
            parse_mode=ParseMode.HTML,
            reply_markup=keyboard_d4_confirm(),
        )
        return ASK_D4_CONFIRM

    ctx.user_data[_CTX]["density_cat"] = choice
    await query.edit_message_text(
        f"✓ Densidad: <b>{choice}</b>\n\n"
        "2/4 — ¿Cuál es la <b>edad</b> del paciente?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard_edad(),
    )
    return ASK_EDAD


async def cb_hu_numeric(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    text = update.message.text.strip().replace(",", ".")
    try:
        hu = float(text)
    except ValueError:
        await update.message.reply_text(
            "❌ Valor inválido. Ingresa solo un número, por ejemplo: 950"
        )
        return ASK_HU_NUMERIC

    cat = hu_to_category(hu)
    ctx.user_data[_CTX]["density_cat"] = cat

    if cat == "D4":
        await update.message.reply_text(
            f"HU ingresado: <b>{hu:.0f}</b> → Categoría <b>D4</b> (&lt; 350 HU)\n\n"
            "⚫ Solo hay 2 implantes D4 en el estudio. ¿Continuar de todas formas?",
            parse_mode=ParseMode.HTML,
            reply_markup=keyboard_d4_confirm(),
        )
        return ASK_D4_CONFIRM

    await update.message.reply_text(
        f"✓ HU ingresado: <b>{hu:.0f}</b> → Categoría <b>{cat}</b>\n\n"
        "2/4 — ¿Cuál es la <b>edad</b> del paciente?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard_edad(),
    )
    return ASK_EDAD


async def cb_d4_confirm(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    action = query.data.split(":")[1]

    if action == "cancel":
        ctx.user_data.pop(_CTX, None)
        await query.edit_message_text(
            "Consulta cancelada. Escribe /start para comenzar de nuevo."
        )
        return ConversationHandler.END

    await query.edit_message_text(
        "⚠️ Continuando con D4 — resultado <b>muy incierto</b>.\n\n"
        "2/4 — ¿Cuál es la <b>edad</b> del paciente?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard_edad(),
    )
    return ASK_EDAD


async def cb_edad(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    edad_rango = int(query.data.split(":")[1])
    ctx.user_data[_CTX]["edad_rango"] = edad_rango

    labels = {1: "≤ 15 años", 2: "16–20 años", 3: "21–30 años", 4: "> 30 años"}
    await query.edit_message_text(
        f"✓ Edad: <b>{labels[edad_rango]}</b>\n\n"
        "3/4 — ¿Cuál es el <b>sexo biológico</b> del paciente?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard_sexo(),
    )
    return ASK_SEXO


async def cb_sexo(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    sexo = int(query.data.split(":")[1])
    ctx.user_data[_CTX]["sexo"] = sexo

    label = "Femenino" if sexo == 1 else "Masculino"
    await query.edit_message_text(
        f"✓ Sexo: <b>{label}</b>\n\n"
        "4/4 — ¿Cuál es el <b>biotipo facial</b>? (análisis cefalométrico)",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard_biotipo(),
    )
    return ASK_BIOTIPO


async def cb_biotipo(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    biotipo_code = int(query.data.split(":")[1])
    ctx.user_data[_CTX]["biotipo_code"] = biotipo_code

    session = ctx.user_data[_CTX]
    message = build_result_message(session)

    await query.edit_message_text(
        message,
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard_new_case(),
    )
    # Limpiar sesión — no persistir datos del paciente
    ctx.user_data.pop(_CTX, None)
    return ConversationHandler.END


async def error_handler(update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Error procesando update: %s", ctx.error, exc_info=ctx.error)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text(
            "❌ Ocurrió un error inesperado. Escribe /start para reiniciar."
        )


# ── Main ────────────────────────────────────────────────────────────────────

def build_app() -> Application:
    conv = ConversationHandler(
        entry_points=[
            CommandHandler("start", cmd_start),
            CallbackQueryHandler(cb_density, pattern=r"^restart$"),
        ],
        states={
            ASK_DENSITY: [
                CallbackQueryHandler(cb_density, pattern=r"^density:"),
            ],
            ASK_HU_NUMERIC: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, cb_hu_numeric),
            ],
            ASK_D4_CONFIRM: [
                CallbackQueryHandler(cb_d4_confirm, pattern=r"^d4:"),
            ],
            ASK_EDAD: [
                CallbackQueryHandler(cb_edad, pattern=r"^edad:"),
            ],
            ASK_SEXO: [
                CallbackQueryHandler(cb_sexo, pattern=r"^sexo:"),
            ],
            ASK_BIOTIPO: [
                CallbackQueryHandler(cb_biotipo, pattern=r"^biotipo:"),
            ],
        },
        fallbacks=[CommandHandler("cancelar", cmd_cancelar)],
        per_message=False,
    )

    app = (
        ApplicationBuilder()
        .token(TELEGRAM_TOKEN)
        .build()
    )
    app.add_handler(conv)
    app.add_handler(CommandHandler("ayuda", cmd_ayuda))
    app.add_error_handler(error_handler)
    return app


def main():
    global ARTIFACT
    ARTIFACT = load_model()

    app = build_app()

    if WEBHOOK_URL:
        logger.info("Modo webhook: %s", WEBHOOK_URL)
        app.run_webhook(
            listen="0.0.0.0",
            port=int(os.getenv("PORT", "8080")),
            webhook_url=WEBHOOK_URL,
            secret_token=os.getenv("WEBHOOK_SECRET", ""),
        )
    else:
        logger.info("Modo polling...")
        app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
