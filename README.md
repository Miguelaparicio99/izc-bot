# IZC Bot — Estimador de riesgo de falla de mini-implantes ortodóncicos

Chatbot de Telegram para estimar la probabilidad de falla de mini-implantes infracigomáticos (IZC) basado en características biológicas del paciente.

**Contexto:** Tesis de postgrado, Universidad del Desarrollo, Santiago. n=40 implantes / 20 pacientes (2022–2025).

---

## ⚠️ Aviso clínico

> Esta herramienta es de **apoyo clínico**, no reemplaza el criterio del especialista. Los resultados son orientativos y se basan en una muestra pequeña (n=38). Los intervalos de confianza son amplios por diseño — eso es honesto, no un defecto.

---

## Estructura del proyecto

```
izc-bot/
├── data/datos_pacientes.csv   # Dataset anonimizado (PPO01–PPO20)
├── model/                     # Directorio para el artefacto (.gitignore al .joblib)
├── entrenar.py                # Script offline de entrenamiento
├── bot.py                     # Bot de Telegram
├── risk_table.py              # Tabla Wilson CI (sin ML)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Instalación y uso local

```bash
# 1. Clonar y crear entorno
git clone <repo>
cd izc-bot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configurar variables de entorno
cp .env.example .env
# Editar .env: completar TELEGRAM_TOKEN (obtener de @BotFather)

# 3. Entrenar el modelo (genera model/modelo_izc.joblib)
python entrenar.py

# 4. Correr el bot en modo polling
python bot.py
```

---

## Flujo de conversación

El bot hace 4 preguntas:

1. **Densidad ósea** (D1/D2/D3/D4 o valor HU exacto)
2. **Edad** del paciente (rangos)
3. **Sexo biológico**
4. **Biotipo facial** (cefalométrico)

Y entrega dos estimados:

- **Estimado principal** — tabla de riesgo Wilson 95% CI por categoría ósea (más confiable)
- **Estimado ajustado** — regresión logística L2 con 4 variables (exploratorio, con disclaimer)

---

## Agregar nuevos pacientes

El bot **nunca recibe datos de pacientes**. El flujo es siempre offline:

```bash
# 1. Agregar fila al CSV (una fila por implante)
nano data/datos_pacientes.csv

# 2. Reentrenar
python entrenar.py

# 3. Si usas Railway/Render: git push → redeploy automático
```

Cuando tengas ≥ 30 eventos de falla (~110 implantes), cambiar en `.env`:
```
MODEL_TIER=1
```
El script activará validación cruzada estratificada y modelos más robustos.

---

## Deploy en Railway (recomendado)

1. Push a GitHub (`.gitignore` excluye `.env` y `.joblib`)
2. Crear proyecto en [railway.app](https://railway.app)
3. Agregar variables de entorno:
   - `TELEGRAM_TOKEN` = tu token
   - `WEBHOOK_URL` = `https://tu-app.up.railway.app/webhook`
4. **Build Command:** `python entrenar.py`
5. **Start Command:** `python bot.py`

Railway ejecuta `entrenar.py` en cada deploy, regenerando el modelo.

---

## Métricas del modelo (Tier 0)

| Categoría | n | Fallas | Riesgo | IC 95% Wilson |
|-----------|---|--------|--------|---------------|
| D1        | 6 | 1      | 16.7%  | [3.0%, 56.4%] |
| D2        | 18| 2      | 11.1%  | [3.1%, 31.3%] |
| D3        | 16| 8      | 50.0%  | [27.8%, 72.2%]|
| D4        | 2 | 2      | —      | Insuficiente  |

> Los ICs son anchos porque n es pequeño. Esto es intencional y honesto.
> AUC-ROC y Brier score se imprimen al correr `python entrenar.py`.

**Por qué NO usamos Random Forest:** con 11 eventos de falla, cualquier modelo no-lineal sobreajusta. Un test set de 4–6 casos puede dar "85% de precisión" por azar puro — indefendible en una comisión académica.

---

## Privacidad

- El bot **no persiste ningún dato del paciente**
- El `TELEGRAM_TOKEN` vive solo en variables de entorno (nunca en código ni en git)
- Los datos ingresados se descartan en RAM al terminar cada conversación

---

## Comandos del bot

| Comando | Descripción |
|---------|-------------|
| `/start` | Inicia una nueva consulta |
| `/ayuda` | Explica las categorías HU y cómo leer el resultado |
| `/cancelar` | Cancela la consulta en curso |
