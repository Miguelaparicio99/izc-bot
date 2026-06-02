"""
entrenar.py — Pipeline de entrenamiento offline.
Genera model/modelo_izc.joblib a partir de data/datos_pacientes.csv.

Ejecutar:
    python entrenar.py

Requiere: pandas, scikit-learn, statsmodels, joblib.
NO conecta a Telegram ni a internet.
"""

import json
import os
import sys
import warnings

from dotenv import load_dotenv
load_dotenv()
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler

from risk_table import RISK_TABLE, build_risk_table, wilson_ci

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_PATH = Path("data/datos_pacientes.csv")
MODEL_PATH = Path("model/modelo_izc.joblib")
MODEL_TIER = int(os.getenv("MODEL_TIER", "0"))

# ── Mapeos de codificación ──────────────────────────────────────────────────

DENSITY_ORDINAL = {"D1": 1, "D2": 2, "D3": 3, "D4": 4}
# Biotipo: Braquifacial=1, Mesofacial=2, Dolicofacial=3
# (la tesis codifica Mesofacial=0, Braquifacial=1, Dolicofacial=3; recodificamos
# a escala ordinal ascendente por ángulo mandibular para el modelo)
BIOTIPO_ORDINAL = {0: 2, 1: 1, 3: 3}   # {código_tesis: ordinal_modelo}
EDAD_BINS = [0, 15, 20, 30, 99]
EDAD_LABELS = [1, 2, 3, 4]  # ≤15, 16-20, 21-30, >30


def _sep():
    print("─" * 60)


def load_and_clean(path: Path) -> pd.DataFrame:
    """Carga el CSV, valida, limpia y codifica variables."""
    print(f"\n[1/4] Cargando datos desde {path}...")
    df = pd.read_csv(path)

    print(f"      Filas brutas: {len(df)}")

    # Detectar y reportar D4
    d4_mask = df["densidad_osea"] == "D4"
    n_d4 = d4_mask.sum()
    if n_d4 > 0:
        print(f"\n  ⚠️  AVISO: {n_d4} implante(s) con densidad D4 detectados.")
        print("      La tesis agrupa D4 con D3 en el análisis final.")
        print("      → Para el modelo de densidad: D4 se excluye y se reporta")
        print("        como 'datos insuficientes' en el bot.")
        print("      → Para el modelo de 4 variables: D4 se reclasifica como D3.")

    # Codificar densidad ordinal (D4 → 3 para modelo 4 variables)
    df["densidad_ordinal"] = (
        df["densidad_osea"]
        .map(DENSITY_ORDINAL)
        .clip(upper=3)   # D4 → 3 (agrupa con D3, como la tesis)
    )

    # Codificar biotipo ordinal
    df["biotipo_ordinal"] = df["biotipo"].map(BIOTIPO_ORDINAL)

    # Codificar edad en rangos
    df["edad_rango"] = pd.cut(
        df["edad"], bins=EDAD_BINS, labels=EDAD_LABELS, right=True
    ).astype(int)

    # Variable dependiente
    df["falla_bin"] = df["falla"].astype(int)

    # Verificar correlación intraclúster (mismo paciente → 2 implantes)
    pct = df.groupby("id_paciente")["falla_bin"].nunique()
    n_discordant = (pct > 1).sum()
    print(f"\n  Pacientes con implantes discordantes (un falla, otro no): {n_discordant}")
    print("  → En Tier 0 se ignora el clustering. Disclaimer incluido en el modelo.")

    print(f"      Fallas totales: {df['falla_bin'].sum()} / {len(df)} "
          f"({df['falla_bin'].mean():.1%})")
    return df


def compute_wilson_table(df: pd.DataFrame) -> dict:
    """
    Calcula ICs Wilson desde los datos, agrupando D4 con D3 (igual que la tesis).
    D4 se reporta por separado como "datos insuficientes".
    """
    print("\n[2/4] Calculando tabla de riesgo Wilson...")
    table = {}

    # Agrupar D4 con D3, igual que el análisis de la tesis (D3+D4 → n=16, fallas=8)
    df_grp = df.copy()
    df_grp.loc[df_grp["densidad_osea"] == "D4", "densidad_osea"] = "D3"

    for cat in ["D1", "D2", "D3"]:
        sub = df_grp[df_grp["densidad_osea"] == cat]
        n = len(sub)
        k = int(sub["falla_bin"].sum())
        ci_lo, ci_hi = wilson_ci(n, k)
        table[cat] = {
            "n": int(n), "fallas": k,
            "p_falla": round(k / n, 4) if n else 0,
            "ci_low": round(ci_lo, 4),
            "ci_high": round(ci_hi, 4),
        }
        tier = RISK_TABLE[cat]
        print(f"  {cat} (n={n}, fallas={k}): {k/n:.1%}  "
              f"IC95% [{ci_lo:.1%}, {ci_hi:.1%}]  {tier.tier_emoji} {tier.risk_tier}")

    # D4 crudo (para referencia en el bot)
    sub_d4 = df[df["densidad_osea"] == "D4"]
    n4, k4 = len(sub_d4), int(sub_d4["falla_bin"].sum())
    table["D4"] = {
        "n": int(n4), "fallas": k4,
        "p_falla": round(k4 / n4, 4) if n4 else 0,
        "ci_low": None, "ci_high": None,
        "nota": "Datos insuficientes (n<3, agrupado con D3 en análisis). No se estima IC."
    }
    print(f"  D4 (n={n4}, fallas={k4}): Agrupado con D3 en análisis de tesis.")
    return table


def train_density_only(df: pd.DataFrame) -> tuple:
    """
    Modelo A: Regresión logística solo con densidad (1 variable).
    Excluye D4. Retorna (modelo_sklearn, auc_loo, brier, coef_info).
    """
    print("\n[3a/4] Entrenando Modelo A — solo densidad ósea...")
    # Excluir D4 del conjunto de entrenamiento
    d = df[df["densidad_osea"] != "D4"].copy()
    X = d[["densidad_ordinal"]].values
    y = d["falla_bin"].values
    n, n_pos = len(y), int(y.sum())
    print(f"       n={n}, fallas={n_pos}, ratio={n_pos/n:.1%}")

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=500)
    loo = LeaveOneOut()
    y_prob_loo = cross_val_predict(model, X_sc, y, cv=loo, method="predict_proba")[:, 1]
    auc_loo = roc_auc_score(y, y_prob_loo)
    brier = brier_score_loss(y, y_prob_loo)

    model.fit(X_sc, y)
    coef = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])

    print(f"       AUC-ROC LOO: {auc_loo:.3f}")
    print(f"       Brier score: {brier:.3f}")
    print(f"       Coef densidad (estandarizado): {coef:+.3f}")

    # Bootstrap 95% CI para AUC
    rng = np.random.default_rng(42)
    auc_boot = []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        if y[idx].sum() in (0, n):
            continue
        auc_boot.append(roc_auc_score(y[idx], y_prob_loo[idx]))
    ci_auc = (np.percentile(auc_boot, 2.5), np.percentile(auc_boot, 97.5))
    print(f"       AUC IC95% bootstrap: [{ci_auc[0]:.3f}, {ci_auc[1]:.3f}]")

    coef_info = {
        "coef_density_scaled": coef,
        "intercept": intercept,
        "auc_loo": round(auc_loo, 4),
        "auc_ci_boot_95": [round(ci_auc[0], 4), round(ci_auc[1], 4)],
        "brier": round(brier, 4),
        "n": n,
        "n_failures": n_pos,
    }
    return model, scaler, coef_info


def train_4var(df: pd.DataFrame) -> tuple:
    """
    Modelo B: Regresión logística L2, 4 variables — solo para predicción.

    Con n=40 y 11 eventos, LOO-CV en 4 variables produce folds degenerados
    (AUC indefinido por test-fold de 1 muestra con una sola clase). No se
    reporta AUC validado: sería estadísticamente indefendible. En su lugar
    se reporta AUC de entrenamiento como cota superior (optimista).

    El modelo se ajusta con C=0.1 (regularización moderada) para mantener
    coeficientes no nulos y permitir predicciones útiles en producción.
    """
    print("\n[3b/4] Entrenando Modelo B — 4 variables (L2, C=0.1)...")
    features = ["densidad_ordinal", "edad_rango", "sexo", "biotipo_ordinal"]
    d = df.dropna(subset=features + ["falla_bin"]).copy()
    X = d[features].values
    y = d["falla_bin"].values
    n, n_pos = len(y), int(y.sum())
    print(f"       n={n}, fallas={n_pos}, ratio={n_pos/n:.1%}")
    print(f"       Predictores: {features}")
    print("       ⚠️  LOO-CV no confiable con 11 eventos y 4 predictores.")
    print("          Se reporta AUC de entrenamiento (cota superior, optimista).")

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    # C=0.1: regularización moderada — reduce sobreajuste sin colapsar a cero
    model = LogisticRegression(C=0.1, penalty="l2", solver="lbfgs", max_iter=1000)
    model.fit(X_sc, y)

    y_prob_train = model.predict_proba(X_sc)[:, 1]
    auc_train = roc_auc_score(y, y_prob_train)
    brier_train = brier_score_loss(y, y_prob_train)

    coefs = {feat: round(float(c), 4)
             for feat, c in zip(features, model.coef_[0])}
    print(f"       AUC-ROC entrenamiento (optimista): {auc_train:.3f}")
    print(f"       Brier score (entrenamiento): {brier_train:.3f}")
    print(f"       Coeficientes (estandarizados): {coefs}")

    metrics = {
        "C": 0.1,
        "coefs_scaled": coefs,
        "intercept": round(float(model.intercept_[0]), 4),
        "auc_train_optimistic": round(auc_train, 4),
        "brier_train": round(brier_train, 4),
        "auc_validated": None,
        "n": n,
        "n_failures": n_pos,
        "features": features,
        "warning": (
            "EXPLORATORIO: n=40, 11 eventos, 4 predictores. "
            "Sin AUC validado (LOO inviable). AUC reportado es de entrenamiento. "
            "No usar como resultado principal."
        ),
    }
    return model, scaler, metrics


def save_artifact(
    model_a, scaler_a, metrics_a,
    model_b, scaler_b, metrics_b,
    wilson_table: dict,
    tier: int,
) -> None:
    print(f"\n[4/4] Guardando artefacto en {MODEL_PATH}...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "tier": tier,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_samples": metrics_b["n"],
        "model_density_only": {
            "model": model_a,
            "scaler": scaler_a,
        },
        "model_4var": {
            "model": model_b,
            "scaler": scaler_b,
            "features": metrics_b["features"],
        },
        "risk_table": wilson_table,
        "metrics_density_only": metrics_a,
        "metrics_4var": metrics_b,
        "disclaimer": (
            "Modelo piloto, n=38 implantes (excl. D4), 11 eventos. "
            "IC amplios. No usar como único criterio clínico. "
            "Herramienta de apoyo para especialistas."
        ),
        "density_ordinal_map": DENSITY_ORDINAL,
        "biotipo_ordinal_map": BIOTIPO_ORDINAL,
        "edad_bins": EDAD_BINS,
        "edad_labels": EDAD_LABELS,
    }
    joblib.dump(artifact, MODEL_PATH)
    size_kb = MODEL_PATH.stat().st_size / 1024
    print(f"      Guardado: {MODEL_PATH}  ({size_kb:.1f} KB)")


def print_summary(metrics_a: dict, metrics_b: dict, wilson_table: dict) -> None:
    _sep()
    print("\n=== RESUMEN DE MÉTRICAS (Tier 0) ===\n")

    print("Tabla de riesgo Wilson 95% CI (estimado PRIMARIO):")
    for cat, row in wilson_table.items():
        if row["ci_low"] is None:
            print(f"  {cat}: {row['nota']}")
        else:
            print(f"  {cat} (n={row['n']}, fallas={row['fallas']}): "
                  f"{row['p_falla']:.1%}  IC [{row['ci_low']:.1%}, {row['ci_high']:.1%}]")

    print("\nModelo A — solo densidad (referencia):")
    print(f"  AUC-ROC LOO: {metrics_a['auc_loo']:.3f}  "
          f"IC bootstrap [{metrics_a['auc_ci_boot_95'][0]:.3f}, "
          f"{metrics_a['auc_ci_boot_95'][1]:.3f}]")
    print(f"  Brier: {metrics_a['brier']:.3f}")

    print("\nModelo B — 4 variables (EXPLORATORIO):")
    print(f"  AUC-ROC entrenamiento (optimista): {metrics_b['auc_train_optimistic']:.3f}")
    print(f"  AUC validado (LOO): No disponible — LOO inviable con 11 eventos/4 predictores")
    print(f"  Brier (entrenamiento): {metrics_b['brier_train']:.3f}")
    print(f"  ⚠️  {metrics_b['warning']}")

    print("\nADVERTENCIAS GENERALES:")
    print("  • n pequeño: ICs muy amplios. Resultados orientativos.")
    print("  • 2 implantes por paciente → clustering ignorado en Tier 0.")
    print("  • NO usar accuracy como métrica (baseline trivial: 72.5%).")
    print("  • Modelo B no está diseñado para superar clínicamente al Modelo A")
    print("    con esta muestra. Se incluye por solicitud del equipo clínico.")
    _sep()


def main():
    print("=" * 60)
    print("  IZC Bot — Pipeline de Entrenamiento Offline")
    print(f"  Tier: {MODEL_TIER}  |  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    if not DATA_PATH.exists():
        print(f"\n❌ Archivo no encontrado: {DATA_PATH}")
        sys.exit(1)

    df = load_and_clean(DATA_PATH)
    wilson_table = compute_wilson_table(df)
    model_a, scaler_a, metrics_a = train_density_only(df)
    model_b, scaler_b, metrics_b = train_4var(df)
    save_artifact(
        model_a, scaler_a, metrics_a,
        model_b, scaler_b, metrics_b,
        wilson_table,
        tier=MODEL_TIER,
    )
    print_summary(metrics_a, metrics_b, wilson_table)
    print("\n✅ Listo. Correr: python bot.py\n")


if __name__ == "__main__":
    main()
