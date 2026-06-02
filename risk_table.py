"""
Tabla de riesgo basada en IC Wilson por categoría de densidad ósea.
Sin dependencias de ML — puede usarse independientemente del modelo.

Datos base: n=40 implantes IZC (Postgrado Ortodoncia UDD, 2022-2025).
Nota: D4 (n=2) fue agrupado con D3 en el análisis original de la tesis
(D3+D4 → 16 implantes, 8 fallas). Se mantiene separado en el CSV para
trazabilidad pero se trata como "datos insuficientes" en el bot.
"""

import math
from typing import NamedTuple


class RiskEstimate(NamedTuple):
    category: str          # "D1", "D2", "D3", "D4"
    n: int                 # total implantes en esa categoría
    failures: int          # fallas observadas
    p_failure: float       # proporción puntual de falla
    ci_low: float          # límite inferior Wilson 95%
    ci_high: float         # límite superior Wilson 95%
    p_success: float       # 1 - p_failure
    risk_tier: str         # "BAJO", "MEDIO", "ALTO", "INDETERMINADO"
    tier_emoji: str        # emoji para el bot


# Tabla empírica derivada de la tesis (D4 agrupado con D3 = análisis original)
# Valores raw del anexo para reproducibilidad:
#   D1: n=6,  fallas=1  → 16.67%
#   D2: n=18, fallas=2  → 11.11%
#   D3: n=16, fallas=8  → 50.00%  (incluye 1 implante D4 del paciente PPO02)
_RAW_DATA = {
    "D1": (6, 1),
    "D2": (18, 2),
    "D3": (16, 8),   # D4 agrupado aquí para coincidir con el análisis de la tesis
    "D4": (2, 2),    # datos crudos; se reporta como "insuficiente" en el bot
}

_Z95 = 1.95996398  # z_{0.975}


def wilson_ci(n: int, k: int, z: float = _Z95) -> tuple[float, float]:
    """
    Intervalo de confianza de Wilson para proporción binomial.
    n: tamaño muestral, k: número de éxitos (aquí, fallas).
    Devuelve (límite_inferior, límite_superior).
    """
    if n == 0:
        return (0.0, 1.0)
    p_hat = k / n
    z2 = z * z
    denominator = 1 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denominator
    margin = (z / denominator) * math.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n))
    return (max(0.0, center - margin), min(1.0, center + margin))


def _tier(p_failure: float, n: int) -> tuple[str, str]:
    """Clasifica el riesgo en tiers. n=0 o n<3 → INDETERMINADO."""
    if n < 3:
        return "INDETERMINADO", "⚫"
    if p_failure < 0.20:
        return "BAJO", "🟢"
    if p_failure < 0.35:
        return "MEDIO", "🟡"
    return "ALTO", "🔴"


def build_risk_table() -> dict[str, RiskEstimate]:
    """
    Construye la tabla de riesgo completa con ICs Wilson.
    Retorna dict: categoria → RiskEstimate.
    """
    table = {}
    for cat, (n, failures) in _RAW_DATA.items():
        p = failures / n if n > 0 else 0.0
        ci_lo, ci_hi = wilson_ci(n, failures)
        tier, emoji = _tier(p, n)
        table[cat] = RiskEstimate(
            category=cat,
            n=n,
            failures=failures,
            p_failure=p,
            ci_low=ci_lo,
            ci_high=ci_hi,
            p_success=1.0 - p,
            risk_tier=tier,
            tier_emoji=emoji,
        )
    return table


def hu_to_category(hu: float) -> str:
    """Convierte unidades Hounsfield a categoría de densidad ósea (Misch)."""
    if hu >= 1250:
        return "D1"
    if hu >= 850:
        return "D2"
    if hu >= 350:
        return "D3"
    if hu >= 150:
        return "D4"
    return "D4"  # <150 HU también tratado como D4


def format_estimate(est: RiskEstimate, source: str = "Wilson") -> str:
    """Formatea un RiskEstimate para mostrar en Telegram (sin emojis de formato)."""
    return (
        f"{est.tier_emoji} *{est.risk_tier}* — Riesgo de falla: {est.p_failure:.1%}\n"
        f"IC 95% Wilson: [{est.ci_low:.1%} – {est.ci_high:.1%}]\n"
        f"Éxito estimado: ~{est.p_success:.0%}\n"
        f"_(Basado en {est.n} implantes {est.category}, fuente: {source})_"
    )


# Pre-instanciado para que el bot lo importe sin recalcular
RISK_TABLE = build_risk_table()


if __name__ == "__main__":
    print("=== Tabla de Riesgo IZC — IC Wilson 95% ===\n")
    for cat, est in RISK_TABLE.items():
        print(f"{cat} (n={est.n}, fallas={est.failures}):")
        print(f"  Riesgo: {est.p_failure:.1%}  IC: [{est.ci_low:.1%}, {est.ci_high:.1%}]")
        print(f"  Tier: {est.tier_emoji} {est.risk_tier}")
        if est.n < 3:
            print("  ⚠️  Datos insuficientes para estimación confiable")
        print()
