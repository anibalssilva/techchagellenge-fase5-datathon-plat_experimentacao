"""
NudgeFinance — Etapa 5: serviço demonstrável (FastAPI).

Recebe os dados de um cliente e retorna a recomendação adaptativa
(canal + dia de contato) com base no posterior Thompson Sampling treinado
em src/train.py (models/policy.json), acompanhada de reason codes.

Execução:
    uvicorn api.main:app --reload
    curl -X POST http://127.0.0.1:8000/recommend \
      -H 'Content-Type: application/json' \
      -d '{"age": 34, "job": "technician", "poutcome": "success"}'

Posicionamento responsável: a plataforma é apoio à decisão de comunicação —
não recomenda comprar/vender/manter produtos financeiros e mantém decisões
sensíveis com humano no loop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

POLICY_PATH = Path(__file__).resolve().parents[1] / "models" / "policy.json"

app = FastAPI(
    title="NudgeFinance Decision API",
    description="Plataforma de experimentação adaptativa (MAB) — Datathon 7MLET",
    version="2.0.0",
)


class Client(BaseModel):
    age: int = Field(..., ge=18, le=100)
    job: str = "unknown"
    marital: str = "unknown"
    education: str = "unknown"
    poutcome: str = "nonexistent"   # resultado de campanha anterior
    campaign: int = Field(1, ge=1)  # nº de contatos nesta campanha


def load_policy() -> dict:
    if not POLICY_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Política não treinada. Execute `python -m src.train` antes.",
        )
    return json.loads(POLICY_PATH.read_text())


@app.get("/health")
def health():
    return {"status": "ok", "policy_available": POLICY_PATH.exists()}


@app.get("/policy/summary")
def policy_summary():
    """Resumo da política aprendida (auditoria/observabilidade)."""
    p = load_policy()
    return {
        "policy": p["policy"],
        "prior": p.get("prior"),
        "arms": [
            {"arm": name, "pulls": c, "conv_rate_estimada": m}
            for name, c, m in zip(p["arm_names"], p["counts"], p["estimated_means"])
        ],
        "metrics_replay": p.get("metrics"),
    }


@app.post("/recommend")
def recommend(client: Client):
    p = load_policy()
    alphas = np.array(p["alphas"])
    betas = np.array(p["betas"])
    # Serving em modo explotação: média do posterior (determinístico e
    # auditável). Em produção online, a amostragem Thompson substituiria esta
    # linha para manter exploração contínua.
    samples = alphas / (alphas + betas)

    # Guardrail simples: fadiga de contato — muitos contatos na campanha atual
    # rebaixa a recomendação para o canal menos intrusivo disponível.
    reason_codes = []
    if client.campaign >= 6:
        cellular_idx = [i for i, n in enumerate(p["arm_names"]) if n.startswith("cellular")]
        samples_masked = np.full_like(samples, -np.inf)
        samples_masked[cellular_idx] = samples[cellular_idx]
        samples = samples_masked
        reason_codes.append("GUARDRAIL_FADIGA_CONTATO: restrito a canal cellular")

    arm = int(np.argmax(samples))
    channel, day = p["arm_names"][arm].split("|")

    reason_codes.append(
        f"TS_POSTERIOR: Beta({alphas[arm]:.0f},{betas[arm]:.0f}) — "
        f"conv. estimada {p['estimated_means'][arm]:.2%}"
    )
    if client.poutcome == "success":
        reason_codes.append("CONTEXTO: sucesso em campanha anterior (propensão elevada)")

    return {
        "recommended_arm": p["arm_names"][arm],
        "channel": channel,
        "day_of_week": day,
        "reason_codes": reason_codes,
        "disclaimer": "Apoio à decisão de comunicação; não constitui recomendação de investimento.",
    }
