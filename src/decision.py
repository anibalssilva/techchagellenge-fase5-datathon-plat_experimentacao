"""
NudgeFinance — núcleo de decisão compartilhado.

Concentra a leitura das políticas treinadas (models/policies.json) e a regra de
recomendação usada tanto pela API (api/main.py) quanto pela plataforma de
experimentação (app/streamlit_app.py). Uma única implementação evita que o
guardrail e o serving do posterior divirjam entre os dois canais.

Serving em modo explotação: usa a média do posterior, determinística e
auditável. Em produção online, a amostragem Thompson substituiria essa linha
para manter exploração contínua — a diferença está isolada em `_score`.

Posicionamento responsável: apoio à decisão de comunicação. Não recomenda
comprar, vender ou manter produto financeiro algum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.segments import resolve_segment, segment_key

POLICIES_PATH = Path(__file__).resolve().parents[1] / "models" / "policies.json"

# Guardrail de fadiga de contato — limiar derivado do log, não arbitrado.
# Na base Kaggle a conversão cai monotonicamente com `campaign`: 13,0% no
# primeiro contato contra 4,3% no oitavo. Em 8 contatos a taxa esperada passa a
# ser inferior a METADE da taxa global (11,3%), ponto a partir do qual insistir
# não se justifica e o sistema recomenda suprimir o contato.
FATIGUE_SUPPRESS_THRESHOLD = 8

DEFAULT_POLICY = "thompson_sampling"


class PolicyUnavailable(RuntimeError):
    """As políticas treinadas não estão disponíveis em disco."""


def load_policies(path: Path | None = None) -> dict:
    p = path or POLICIES_PATH
    if not p.exists():
        raise PolicyUnavailable(
            "Políticas não treinadas. Execute `python -m src.train` antes."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def available_policies(bundle: dict) -> list[str]:
    return list(bundle["policies"])


def _segment_snapshot(bundle: dict, policy: str, seg_key: str) -> tuple[str, dict]:
    """Resolve o segmento (com fallback hierárquico) e devolve seu snapshot."""
    segmentos = bundle["policies"][policy]["segments"]
    efetivo = resolve_segment(seg_key, segmentos)
    return efetivo, segmentos[efetivo]


def _score(snapshot: dict) -> np.ndarray:
    """Pontuação por braço no serving. Determinística e auditável.

    Para o Thompson Sampling usa a **média do posterior**, alpha/(alpha+beta),
    que incorpora o prior hierárquico. Usar a média empírica crua
    (`estimated_means` = recompensas/seleções) descartaria justamente o
    shrinkage aplicado no treino: em células rasas ela assume valores
    implausíveis — chegamos a ver 70% de conversão estimada num segmento, com a
    taxa global em 11% — e o serving decidiria por ruído amostral.

    Epsilon-Greedy e UCB1 não mantêm posterior; para eles a média empírica é o
    critério que os próprios algoritmos usam ao selecionar, então é o valor
    coerente a expor.
    """
    if "alphas" in snapshot and "betas" in snapshot:
        a = np.asarray(snapshot["alphas"], dtype=float)
        b = np.asarray(snapshot["betas"], dtype=float)
        return a / (a + b)
    return np.asarray(snapshot["estimated_means"], dtype=float)


def recommend(bundle: dict, *, age: int, poutcome: str = "nonexistent",
              campaign: int = 1, policy: str = DEFAULT_POLICY) -> dict:
    """Recomenda canal × dia para um cliente, sob uma política escolhida."""
    if policy not in bundle["policies"]:
        raise KeyError(
            f"Política '{policy}' não existe. Disponíveis: {available_policies(bundle)}"
        )

    chave = segment_key(age, poutcome, campaign)
    efetivo, snap = _segment_snapshot(bundle, policy, chave)

    reason_codes: list[str] = []
    if efetivo != chave:
        reason_codes.append(
            f"SEGMENTO_COLAPSADO: '{chave}' tem volume insuficiente para posterior "
            f"próprio; decidido pelo segmento '{efetivo}'"
        )
    else:
        reason_codes.append(f"SEGMENTO: {efetivo}")

    # ── Guardrail de fadiga: suprime o contato, não troca o canal ──
    # Trocar de canal seria inócuo (celular domina o ranking em todos os
    # segmentos, então mascarar telefone nunca muda o argmax). Suprimir é a
    # ação que corresponde ao que "fadiga" significa.
    if campaign >= FATIGUE_SUPPRESS_THRESHOLD:
        reason_codes.append(
            f"GUARDRAIL_FADIGA: {campaign} contatos nesta campanha — conversão "
            f"esperada abaixo de metade da taxa global; contato suprimido"
        )
        return {
            "policy": policy,
            "segment_requested": chave,
            "segment_effective": efetivo,
            "action": "suppress",
            "recommended_arm": None,
            "channel": None,
            "day_of_week": None,
            "estimated_conversion": None,
            "guardrail_triggered": True,
            "reason_codes": reason_codes,
            "disclaimer": DISCLAIMER,
        }

    scores = _score(snap)
    arm = int(np.argmax(scores))
    nome = snap["arm_names"][arm]
    canal, dia = nome.split("|")

    reason_codes.append(
        f"POSTERIOR: {nome} com conversão estimada {scores[arm]:.2%} "
        f"({snap['counts'][arm]} seleções no replay)"
    )
    if poutcome == "success":
        reason_codes.append("CONTEXTO: sucesso em campanha anterior (propensão elevada)")
    if campaign >= FATIGUE_SUPPRESS_THRESHOLD - 3:
        reason_codes.append(
            f"ATENÇÃO: {campaign} contatos — a {FATIGUE_SUPPRESS_THRESHOLD}º "
            "abordagem o guardrail suprime o contato"
        )

    return {
        "policy": policy,
        "segment_requested": chave,
        "segment_effective": efetivo,
        "action": "contact",
        "recommended_arm": nome,
        "channel": canal,
        "day_of_week": dia,
        "estimated_conversion": round(float(scores[arm]), 4),
        "guardrail_triggered": False,
        "reason_codes": reason_codes,
        "disclaimer": DISCLAIMER,
    }


def compare(bundle: dict, *, age: int, poutcome: str = "nonexistent",
            campaign: int = 1) -> dict:
    """Decisão de TODAS as políticas para o mesmo cliente, lado a lado.

    É o núcleo da plataforma de experimentação: expõe onde as políticas
    divergem para um mesmo perfil, tornando o trade-off entre exploração e
    explotação observável em vez de abstrato.
    """
    saida = {
        p: recommend(bundle, age=age, poutcome=poutcome, campaign=campaign, policy=p)
        for p in available_policies(bundle)
    }

    # Baseline entra na comparação como a regra fixa legada, sem personalização.
    regra = bundle["baseline"]["fixed_arm"]
    canal, dia = regra.split("|")
    saida["baseline"] = {
        "policy": "baseline",
        "segment_requested": segment_key(age, poutcome, campaign),
        "segment_effective": "—",
        "action": "contact",
        "recommended_arm": regra,
        "channel": canal,
        "day_of_week": dia,
        "estimated_conversion": bundle["metrics"]["baseline"],
        "guardrail_triggered": False,
        "reason_codes": [f"REGRA_FIXA: sempre {regra}, sem personalização"],
        "disclaimer": DISCLAIMER,
    }

    bracos = {v["recommended_arm"] for v in saida.values() if v["recommended_arm"]}
    saida["_meta"] = {
        "distinct_arms": len(bracos),
        "policies_diverge": len(bracos) > 1,
    }
    return saida


DISCLAIMER = (
    "Apoio à decisão de comunicação; não constitui recomendação de investimento."
)
