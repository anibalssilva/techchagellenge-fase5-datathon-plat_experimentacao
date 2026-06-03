"""
api/main.py — NudgeFinance Decision API

Endpoint principal: POST /api/v1/decide
Recebe contexto do usuário, retorna braço selecionado + reason codes + log auditável.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import structlog
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from bandit.algorithms.bandits import ThompsonSampling
from simulator.generate_data import OFFER_CATALOG

# ──────────────────────────────────────────────
# Configuração
# ──────────────────────────────────────────────
POLICY_VERSION = "v1.0.0"
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", "logs/decisions.jsonl"))
AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

log = structlog.get_logger()

# ──────────────────────────────────────────────
# Mapa cluster → braços elegíveis (inicializado no startup)
# ──────────────────────────────────────────────
CLUSTER_ARMS: dict[str, list[str]] = {}
BANDITS: dict[str, ThompsonSampling] = {}


def init_bandits() -> None:
    global CLUSTER_ARMS, BANDITS
    for arm in OFFER_CATALOG:
        clusters = (
            [arm["cluster"]]
            if arm["cluster"] != "all"
            else [
                "conservador_ansioso", "conservador_reativo", "moderado_hesitante",
                "agressivo_impulsivo", "super_agressivo_overconfidence", "disengaged",
            ]
        )
        for c in clusters:
            CLUSTER_ARMS.setdefault(c, [])
            if arm["arm_id"] not in CLUSTER_ARMS[c]:
                CLUSTER_ARMS[c].append(arm["arm_id"])

    for cluster, arms in CLUSTER_ARMS.items():
        BANDITS[cluster] = ThompsonSampling(arms, seed=42)


# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────
app = FastAPI(
    title="NudgeFinance — Decision API",
    description="Plataforma de experimentação adaptativa com Multi-Armed Bandit para nudges financeiros",
    version=POLICY_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    init_bandits()
    log.info("NudgeFinance API iniciada", policy_version=POLICY_VERSION, clusters=list(BANDITS.keys()))


# ──────────────────────────────────────────────
# Schemas de entrada e saída
# ──────────────────────────────────────────────

class DecisionRequest(BaseModel):
    user_id: str = Field(..., description="ID único do usuário (não-PII em produção)")
    cluster: str = Field(..., description="Cluster comportamental do usuário")
    behavioral_state: str = Field(..., description="Estado inferido: anxiety|loss_aversion|impulsivity|overconfidence|apathy")
    session_opens_last_hour: int = Field(0, ge=0, description="Aberturas do app na última hora")
    asset_queries_last_30min: int = Field(0, ge=0, description="Consultas de ativos nos últimos 30min")
    pending_sale_minutes: int = Field(0, ge=0, description="Minutos desde início de venda pendente")
    volume_deviation_pct: float = Field(0.0, description="Desvio de volume vs. padrão do perfil (%)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": "usr_0001",
                "cluster": "conservador_ansioso",
                "behavioral_state": "anxiety",
                "session_opens_last_hour": 8,
                "asset_queries_last_30min": 4,
                "pending_sale_minutes": 0,
                "volume_deviation_pct": 0.0,
            }
        }
    }


class DecisionResponse(BaseModel):
    arm_id: str
    message: str
    category: str
    channel: str
    reason_codes: list[str]
    policy_version: str
    experiment_id: str
    guardrail_triggered: bool
    guardrail_reason: str | None
    timestamp: str


class FeedbackRequest(BaseModel):
    event_id: str
    arm_id: str
    reward: float = Field(..., ge=0.0, le=1.0, description="Recompensa observada (0 ou 1)")
    cluster: str
    delay_hours: int = Field(0, description="Horas de delay da recompensa (delayed reward)")


# ──────────────────────────────────────────────
# Guardrails
# ──────────────────────────────────────────────

def check_guardrails(req: DecisionRequest) -> tuple[bool, str | None]:
    """
    Verifica condições que requerem ação especial ou human-in-the-loop.
    Retorna (guardrail_triggered, reason).
    """
    if req.volume_deviation_pct > 300:
        return True, "volume_extremamente_alto: revisão humana recomendada"
    if req.session_opens_last_hour > 20:
        return True, "frequencia_extrema: possível estado emocional severo"
    return False, None


def get_arm_info(arm_id: str) -> dict:
    for arm in OFFER_CATALOG:
        if arm["arm_id"] == arm_id:
            return arm
    return {}


def compute_reason_codes(req: DecisionRequest) -> list[str]:
    codes = [f"cluster_{req.cluster}"]
    if req.session_opens_last_hour >= 5:
        codes.append("high_session_frequency")
    if req.asset_queries_last_30min >= 3:
        codes.append("high_asset_queries")
    if req.pending_sale_minutes > 30:
        codes.append("pending_sale_detected")
    if req.volume_deviation_pct > 50:
        codes.append("volume_above_profile")
    codes.append(f"behavioral_state_{req.behavioral_state}")
    return codes


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@app.post("/api/v1/decide", response_model=DecisionResponse, tags=["Decision"])
async def decide(req: DecisionRequest, request: Request):
    """
    Endpoint de decisão principal.
    Recebe contexto do usuário e retorna o nudge selecionado pelo MAB.
    Gera log auditável com reason codes e versão da política.
    """
    # Valida cluster
    if req.cluster not in BANDITS:
        raise HTTPException(
            status_code=422,
            detail=f"Cluster '{req.cluster}' inválido. Disponíveis: {list(BANDITS.keys())}",
        )

    # Guardrails
    guardrail, guardrail_reason = check_guardrails(req)

    # Seleciona braço via MAB
    bandit = BANDITS[req.cluster]
    arm_id = bandit.select_arm()
    arm_info = get_arm_info(arm_id)

    reason_codes = compute_reason_codes(req)
    if guardrail:
        reason_codes.append("guardrail_triggered")

    timestamp = datetime.now(timezone.utc).isoformat()
    event_id = f"evt_{req.user_id}_{int(datetime.now(timezone.utc).timestamp())}"

    response = DecisionResponse(
        arm_id=arm_id,
        message=arm_info.get("message", ""),
        category=arm_info.get("category", ""),
        channel=arm_info.get("channel", "in_app"),
        reason_codes=reason_codes,
        policy_version=POLICY_VERSION,
        experiment_id=f"exp_thompson_{req.cluster}",
        guardrail_triggered=guardrail,
        guardrail_reason=guardrail_reason,
        timestamp=timestamp,
    )

    # Log auditável imutável
    audit_entry = {
        "event_id": event_id,
        "timestamp": timestamp,
        "user_id": req.user_id,
        "cluster": req.cluster,
        "behavioral_state": req.behavioral_state,
        "arm_id": arm_id,
        "category": arm_info.get("category", ""),
        "reason_codes": reason_codes,
        "guardrail_triggered": guardrail,
        "guardrail_reason": guardrail_reason,
        "policy_version": POLICY_VERSION,
        "context": {
            "session_opens_last_hour": req.session_opens_last_hour,
            "asset_queries_last_30min": req.asset_queries_last_30min,
            "pending_sale_minutes": req.pending_sale_minutes,
            "volume_deviation_pct": req.volume_deviation_pct,
        },
    }

    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")

    log.info("decision_made", **{k: v for k, v in audit_entry.items() if k != "context"})

    return response


@app.post("/api/v1/feedback", tags=["Feedback"])
async def feedback(req: FeedbackRequest):
    """
    Recebe feedback de recompensa (imediata ou atrasada) e atualiza o posterior do MAB.
    Suporte a delayed rewards: reward pode chegar horas após a decisão.
    """
    if req.cluster not in BANDITS:
        raise HTTPException(status_code=422, detail=f"Cluster '{req.cluster}' inválido.")

    BANDITS[req.cluster].update(req.arm_id, req.reward)

    log.info(
        "reward_received",
        event_id=req.event_id,
        arm_id=req.arm_id,
        reward=req.reward,
        cluster=req.cluster,
        delay_hours=req.delay_hours,
    )

    return {"status": "ok", "message": f"Posterior atualizado para braço '{req.arm_id}' no cluster '{req.cluster}'"}


@app.get("/api/v1/policy/summary", tags=["Policy"])
async def policy_summary():
    """Retorna o estado atual dos posteriors por cluster e braço."""
    return {
        "policy_version": POLICY_VERSION,
        "clusters": {
            cluster: bandit.summary()
            for cluster, bandit in BANDITS.items()
        },
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy", "policy_version": POLICY_VERSION, "clusters": list(BANDITS.keys())}


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def start():
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    start()
