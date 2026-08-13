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

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.decision import POLICY_PATH, PolicyUnavailable
from src.decision import load_policy as _load_policy
from src.decision import recommend as _recommend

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
    try:
        return _load_policy()
    except PolicyUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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
    return _recommend(
        load_policy(), campaign=client.campaign, poutcome=client.poutcome
    )
