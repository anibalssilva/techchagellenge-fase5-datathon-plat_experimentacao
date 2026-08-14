"""
NudgeFinance — Etapa 5: serviço de decisão (FastAPI).

Recebe os dados de um cliente e devolve a abordagem recomendada (canal × dia)
segundo a política treinada em src/train.py, acompanhada dos reason codes que
justificam a escolha.

Endpoints:
    POST /recommend        recomendação sob uma política
    POST /compare          decisão de TODAS as políticas lado a lado
    GET  /policy/summary   auditoria: métricas, segmentos e posteriors
    GET  /segments         catálogo de segmentos treinados
    GET  /health           liveness

Execução:
    uvicorn api.main:app --reload
    curl -X POST http://127.0.0.1:8000/recommend \
      -H 'Content-Type: application/json' \
      -d '{"age": 34, "poutcome": "success", "campaign": 2}'

Posicionamento responsável: apoio à decisão de comunicação — não recomenda
comprar, vender ou manter produtos financeiros; decisões sensíveis permanecem
com humano no loop.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.decision import (DEFAULT_POLICY, FATIGUE_SUPPRESS_THRESHOLD,
                          POLICIES_PATH, PolicyUnavailable, available_policies)
from src.decision import compare as _compare
from src.decision import load_policies as _load
from src.decision import recommend as _recommend

app = FastAPI(
    title="NudgeFinance Decision API",
    description=(
        "Plataforma de experimentação adaptativa (Multi-Armed Bandit) — "
        "Datathon 7MLET, Pós Tech FIAP, Fase 5. Apoio à decisão de comunicação: "
        "não constitui recomendação de investimento."
    ),
    version="2.0.0",
)


class Client(BaseModel):
    """Perfil do cliente.

    As políticas segmentadas usam idade, `poutcome` e fadiga (a chave do
    segmento). As contextuais usam adicionalmente profissão, estado civil,
    escolaridade e histórico de contatos — todas as variáveis do log.
    """

    age: int = Field(..., ge=18, le=100, description="Idade")
    job: str = Field("unknown", description="Profissão — usada pelas políticas contextuais")
    marital: str = Field("unknown", description="Estado civil — políticas contextuais")
    education: str = Field("unknown", description="Escolaridade — políticas contextuais")
    poutcome: str = Field("nonexistent", description="Resultado da campanha anterior")
    campaign: int = Field(1, ge=1, description="Contatos nesta campanha")
    previous: int = Field(0, ge=0, description="Contatos em campanhas anteriores")
    pdays: int = Field(999, description="Dias desde o último contato (999 = nunca)")
    policy: str = Field(DEFAULT_POLICY, description="Política a consultar")

    def perfil(self) -> dict:
        return self.model_dump(exclude={"policy"})


def load_bundle() -> dict:
    try:
        return _load()
    except PolicyUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health():
    return {
        "status": "ok",
        "policies_available": POLICIES_PATH.exists(),
        "fatigue_threshold": FATIGUE_SUPPRESS_THRESHOLD,
    }


@app.get("/segments")
def segments():
    """Catálogo de segmentos treinados, com volume e conversão observada."""
    b = load_bundle()
    return {
        "n_segments": len(b["segments"]),
        "segments": b["segments"],
        "profile": b.get("segment_profile", []),
    }


@app.get("/policy/summary")
def policy_summary(policy: str = DEFAULT_POLICY):
    """Auditoria da política: métricas comparativas e posterior por segmento."""
    b = load_bundle()
    if policy not in b["policies"]:
        raise HTTPException(
            status_code=404,
            detail=f"Política '{policy}' não existe. Disponíveis: {available_policies(b)}",
        )
    return {
        "policy": policy,
        "params": b["params"],
        "metrics": b["metrics"],
        "metrics_full": b["metrics_full"],
        "uplift_ts_vs_baseline": b["uplift_ts_vs_baseline"],
        "uplift_ts_vs_baseline_rel": b["uplift_ts_vs_baseline_rel"],
        "segments": b["policies"][policy]["segments"],
    }


@app.post("/recommend")
def recommend(client: Client):
    try:
        return _recommend(load_bundle(), policy=client.policy, **client.perfil())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/compare")
def compare(client: Client):
    """Decisão de todas as políticas para o mesmo cliente.

    É o endpoint que sustenta a plataforma de experimentação: mostra onde as
    políticas divergem para um mesmo perfil, incluindo as duas famílias —
    segmentadas (decidem por célula) e contextuais (decidem por vetor de
    features com todas as variáveis).
    """
    return _compare(load_bundle(), **client.perfil())
