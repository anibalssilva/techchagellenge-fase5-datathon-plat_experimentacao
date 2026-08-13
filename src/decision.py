"""
NudgeFinance — núcleo de decisão compartilhado.

Concentra a leitura da política treinada (models/policy.json) e a regra de
recomendação usada tanto pela API (api/main.py) quanto pela interface
Streamlit (app/streamlit_app.py). Manter uma única implementação evita que o
guardrail de fadiga e o serving do posterior divirjam entre os dois canais.

Posicionamento responsável: apoio à decisão de comunicação — não recomenda
comprar/vender/manter produtos financeiros.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

POLICY_PATH = Path(__file__).resolve().parents[1] / "models" / "policy.json"

# A partir de quantos contatos na campanha atual o guardrail de fadiga age.
FATIGUE_THRESHOLD = 6


class PolicyUnavailable(RuntimeError):
    """A política treinada não está disponível em disco."""


def load_policy(path: Path | None = None) -> dict:
    p = path or POLICY_PATH
    if not p.exists():
        raise PolicyUnavailable(
            "Política não treinada. Execute `python -m src.train` antes."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def recommend(policy: dict, *, campaign: int = 1, poutcome: str = "nonexistent") -> dict:
    """Recomenda braço (canal|dia) a partir do posterior Beta treinado.

    Serving em modo explotação: usa a média do posterior — determinístico e
    auditável. Em produção online, a amostragem Thompson substituiria esta
    linha para manter exploração contínua.
    """
    alphas = np.asarray(policy["alphas"], dtype=float)
    betas = np.asarray(policy["betas"], dtype=float)
    samples = alphas / (alphas + betas)

    reason_codes: list[str] = []

    # Guardrail: fadiga de contato — muitos contatos na campanha atual
    # restringem a recomendação ao canal menos intrusivo disponível.
    guardrail_ativo = campaign >= FATIGUE_THRESHOLD
    if guardrail_ativo:
        cellular_idx = [
            i for i, n in enumerate(policy["arm_names"]) if n.startswith("cellular")
        ]
        masked = np.full_like(samples, -np.inf)
        masked[cellular_idx] = samples[cellular_idx]
        samples = masked
        reason_codes.append(
            f"GUARDRAIL_FADIGA_CONTATO: {campaign} contatos nesta campanha — "
            "restrito a canal cellular"
        )

    arm = int(np.argmax(samples))
    channel, day = policy["arm_names"][arm].split("|")

    reason_codes.append(
        f"TS_POSTERIOR: Beta({alphas[arm]:.0f},{betas[arm]:.0f}) — "
        f"conv. estimada {policy['estimated_means'][arm]:.2%}"
    )
    if poutcome == "success":
        reason_codes.append("CONTEXTO: sucesso em campanha anterior (propensão elevada)")

    return {
        "recommended_arm": policy["arm_names"][arm],
        "channel": channel,
        "day_of_week": day,
        "estimated_conversion": float(policy["estimated_means"][arm]),
        "guardrail_triggered": guardrail_ativo,
        "reason_codes": reason_codes,
        "disclaimer": (
            "Apoio à decisão de comunicação; não constitui recomendação de investimento."
        ),
    }
