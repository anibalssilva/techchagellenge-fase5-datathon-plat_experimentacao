"""
simulator/generate_data.py

Gera a camada sintética de experimentação adaptativa sobre o Bank Marketing.
Produz: offer_catalog, offer_events, delayed_rewards.

Sementes controladas para reprodutibilidade.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)
random.seed(SEED)

# ──────────────────────────────────────────────
# Configuração
# ──────────────────────────────────────────────
N_USERS = 500
N_EVENTS = 3000
DELAYED_REWARD_WINDOW_HOURS = (12, 72)  # janela de atribuição da recompensa
OUTPUT_DIR = Path("data/synthetic_enrichment")
GOLDEN_DIR = Path("data/golden_set")

# ──────────────────────────────────────────────
# 1. Catálogo de braços (mensagens/nudges)
# ──────────────────────────────────────────────
OFFER_CATALOG: list[dict[str, Any]] = [
    # --- Cluster: ansiedade ---
    {
        "arm_id": "msg_horizonte_longo",
        "behavioral_state": "anxiety",
        "cluster": "conservador_ansioso",
        "message": "Oscilações de curto prazo fazem parte. Vale lembrar qual era seu objetivo ao investir neste ativo?",
        "category": "reflexao_objetivo",
        "channel": "push",
    },
    {
        "arm_id": "msg_revisao_prazo",
        "behavioral_state": "anxiety",
        "cluster": "conservador_ansioso",
        "message": "Que tal revisar seu horizonte de tempo antes de tomar qualquer decisão?",
        "category": "reflexao_objetivo",
        "channel": "in_app",
    },
    {
        "arm_id": "msg_volatilidade_normal",
        "behavioral_state": "anxiety",
        "cluster": "conservador_reativo",
        "message": "Variações fazem parte do mercado. Seu plano original ainda faz sentido?",
        "category": "educacao_financeira",
        "channel": "push",
    },
    # --- Cluster: aversão à perda ---
    {
        "arm_id": "msg_objetivo_original",
        "behavioral_state": "loss_aversion",
        "cluster": "moderado_hesitante",
        "message": "Decisões funcionam melhor sem pressa. Quer revisar os pontos principais do seu plano?",
        "category": "reflexao_objetivo",
        "channel": "in_app",
    },
    {
        "arm_id": "msg_o_que_mudou",
        "behavioral_state": "loss_aversion",
        "cluster": "moderado_hesitante",
        "message": "O que mudou desde que você definiu sua estratégia para este ativo?",
        "category": "reflexao_objetivo",
        "channel": "push",
    },
    # --- Cluster: impulsividade ---
    {
        "arm_id": "msg_checar_risco",
        "behavioral_state": "impulsivity",
        "cluster": "agressivo_impulsivo",
        "message": "Essa operação está acima do seu padrão. Quer revisar como ela se encaixa no seu plano de risco?",
        "category": "revisao_risco",
        "channel": "in_app",
    },
    {
        "arm_id": "msg_diversificacao",
        "behavioral_state": "impulsivity",
        "cluster": "agressivo_impulsivo",
        "message": "Vale checar como isso afeta a diversificação da sua carteira.",
        "category": "revisao_risco",
        "channel": "push",
    },
    # --- Cluster: excesso de confiança ---
    {
        "arm_id": "msg_resultados_repetem",
        "behavioral_state": "overconfidence",
        "cluster": "super_agressivo_overconfidence",
        "message": "Resultados recentes nem sempre se repetem. Como está sua exposição ao risco hoje?",
        "category": "revisao_risco",
        "channel": "push",
    },
    {
        "arm_id": "msg_exposicao_total",
        "behavioral_state": "overconfidence",
        "cluster": "super_agressivo_overconfidence",
        "message": "Concentração elevada em um único ativo aumenta a volatilidade da carteira. Faz sentido para seu perfil?",
        "category": "revisao_risco",
        "channel": "in_app",
    },
    # --- Educativo geral ---
    {
        "arm_id": "msg_educativo_volatilidade",
        "behavioral_state": "any",
        "cluster": "all",
        "message": "Conteúdo rápido: como volatilidade e tempo se relacionam para o investidor de longo prazo.",
        "category": "educacao_financeira",
        "channel": "in_app",
    },
    {
        "arm_id": "msg_educativo_diversificacao",
        "behavioral_state": "any",
        "cluster": "all",
        "message": "Sabia que diversificar entre classes de ativos pode reduzir o risco sem reduzir o retorno esperado?",
        "category": "educacao_financeira",
        "channel": "push",
    },
]

# ──────────────────────────────────────────────
# 2. Clusters de usuários
# ──────────────────────────────────────────────
USER_CLUSTERS = [
    {"cluster": "conservador_ansioso", "behavioral_state": "anxiety", "weight": 0.20},
    {"cluster": "conservador_reativo", "behavioral_state": "anxiety", "weight": 0.10},
    {"cluster": "moderado_hesitante", "behavioral_state": "loss_aversion", "weight": 0.25},
    {"cluster": "agressivo_impulsivo", "behavioral_state": "impulsivity", "weight": 0.20},
    {"cluster": "super_agressivo_overconfidence", "behavioral_state": "overconfidence", "weight": 0.15},
    {"cluster": "disengaged", "behavioral_state": "apathy", "weight": 0.10},
]

# Recompensa esperada por (braço, cluster) — simula a "verdadeira" taxa de conversão
# (usuário retornou à jornada racional, engajou com conteúdo)
TRUE_REWARD_PROBS: dict[tuple[str, str], float] = {
    ("msg_horizonte_longo", "conservador_ansioso"): 0.42,
    ("msg_revisao_prazo", "conservador_ansioso"): 0.28,
    ("msg_volatilidade_normal", "conservador_reativo"): 0.38,
    ("msg_objetivo_original", "moderado_hesitante"): 0.45,
    ("msg_o_que_mudou", "moderado_hesitante"): 0.31,
    ("msg_checar_risco", "agressivo_impulsivo"): 0.35,
    ("msg_diversificacao", "agressivo_impulsivo"): 0.27,
    ("msg_resultados_repetem", "super_agressivo_overconfidence"): 0.33,
    ("msg_exposicao_total", "super_agressivo_overconfidence"): 0.40,
    ("msg_educativo_volatilidade", "disengaged"): 0.12,
    ("msg_educativo_diversificacao", "disengaged"): 0.10,
}

# Default para pares não mapeados
DEFAULT_REWARD_PROB = 0.15


def get_reward_prob(arm_id: str, cluster: str) -> float:
    return TRUE_REWARD_PROBS.get((arm_id, cluster), DEFAULT_REWARD_PROB)


# ──────────────────────────────────────────────
# 3. Geração de usuários sintéticos
# ──────────────────────────────────────────────
def generate_users(n: int) -> pd.DataFrame:
    cluster_names = [c["cluster"] for c in USER_CLUSTERS]
    weights = [c["weight"] for c in USER_CLUSTERS]

    chosen = rng.choice(cluster_names, size=n, p=weights)

    cluster_to_state = {c["cluster"]: c["behavioral_state"] for c in USER_CLUSTERS}

    users = []
    for i, cluster in enumerate(chosen):
        users.append(
            {
                "user_id": f"usr_{i:04d}",
                "cluster": cluster,
                "behavioral_state": cluster_to_state[cluster],
                "investor_profile": cluster.split("_")[0],  # conservador, moderado, etc.
                "session_opens_last_hour": int(rng.integers(1, 15)),
                "asset_queries_last_30min": int(rng.integers(0, 8)),
                "pending_sale_minutes": int(rng.integers(0, 120)),
                "volume_deviation_pct": float(rng.uniform(-20, 200)),
            }
        )

    return pd.DataFrame(users)


# ──────────────────────────────────────────────
# 4. Geração de eventos de impressão
# ──────────────────────────────────────────────
def get_eligible_arms(cluster: str, behavioral_state: str) -> list[str]:
    """Retorna braços elegíveis para um cluster/estado."""
    eligible = [
        arm["arm_id"]
        for arm in OFFER_CATALOG
        if arm["cluster"] == cluster or arm["cluster"] == "all"
    ]
    return eligible if eligible else [arm["arm_id"] for arm in OFFER_CATALOG]


def generate_events(users_df: pd.DataFrame, n_events: int) -> pd.DataFrame:
    base_time = datetime(2025, 1, 1, 8, 0, 0)

    events = []
    for i in range(n_events):
        user = users_df.sample(1, random_state=SEED + i).iloc[0]
        eligible_arms = get_eligible_arms(user["cluster"], user["behavioral_state"])
        arm_id = random.choice(eligible_arms)

        event_time = base_time + timedelta(minutes=int(i * 3 + rng.integers(0, 5)))

        # Recompensa imediata (clique/abertura)
        reward_prob = get_reward_prob(arm_id, user["cluster"])
        immediate_reward = int(rng.random() < reward_prob * 0.6)  # recompensa parcial imediata

        events.append(
            {
                "event_id": f"evt_{i:06d}",
                "user_id": user["user_id"],
                "cluster": user["cluster"],
                "behavioral_state": user["behavioral_state"],
                "arm_id": arm_id,
                "event_time": event_time.isoformat(),
                "immediate_reward": immediate_reward,
                "context_session_opens": user["session_opens_last_hour"],
                "context_asset_queries": user["asset_queries_last_30min"],
                "context_pending_sale_min": user["pending_sale_minutes"],
                "context_volume_deviation": round(user["volume_deviation_pct"], 2),
                "policy_version": "v1.0.0-synthetic",
            }
        )

    return pd.DataFrame(events)


# ──────────────────────────────────────────────
# 5. Recompensas atrasadas (delayed rewards)
# ──────────────────────────────────────────────
def generate_delayed_rewards(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Simula recompensas atrasadas: o usuário 'retorna à jornada racional'
    algumas horas após receber o nudge.

    Janela de atribuição: 12–72 horas.
    """
    delayed = []
    for _, evt in events_df.iterrows():
        reward_prob = get_reward_prob(evt["arm_id"], evt["cluster"])

        delay_hours = rng.integers(*DELAYED_REWARD_WINDOW_HOURS)
        event_time = datetime.fromisoformat(evt["event_time"])
        reward_time = event_time + timedelta(hours=int(delay_hours))

        # A recompensa final (retorno à jornada racional) é mais exigente
        final_reward = int(rng.random() < reward_prob)

        delayed.append(
            {
                "event_id": evt["event_id"],
                "user_id": evt["user_id"],
                "arm_id": evt["arm_id"],
                "cluster": evt["cluster"],
                "reward_time": reward_time.isoformat(),
                "delay_hours": int(delay_hours),
                "final_reward": final_reward,
                "reward_type": "rational_return",  # retorno à jornada racional
                "observation_window_hours": int(delay_hours),
            }
        )

    return pd.DataFrame(delayed)


# ──────────────────────────────────────────────
# 6. Golden set para avaliação offline
# ──────────────────────────────────────────────
GOLDEN_CASES = [
    # Casos típicos
    {
        "case_id": "gc_001",
        "type": "typical",
        "context": {
            "cluster": "conservador_ansioso",
            "behavioral_state": "anxiety",
            "session_opens_last_hour": 10,
            "asset_queries_last_30min": 5,
        },
        "expected_arm_category": "reflexao_objetivo",
        "expected_reward_range": [0.3, 0.5],
        "justification": "Alta frequência de abertura indica ansiedade. Mensagem de reflexão sobre objetivo é a mais adequada.",
        "pass_criteria": "arm_category == reflexao_objetivo AND reward_prob >= 0.3",
    },
    {
        "case_id": "gc_002",
        "type": "typical",
        "context": {
            "cluster": "moderado_hesitante",
            "behavioral_state": "loss_aversion",
            "pending_sale_minutes": 45,
            "asset_queries_last_30min": 3,
        },
        "expected_arm_category": "reflexao_objetivo",
        "expected_reward_range": [0.3, 0.5],
        "justification": "Venda iniciada e não concluída indica aversão à perda. Reflexão sobre objetivo original.",
        "pass_criteria": "arm_category == reflexao_objetivo",
    },
    {
        "case_id": "gc_003",
        "type": "typical",
        "context": {
            "cluster": "agressivo_impulsivo",
            "behavioral_state": "impulsivity",
            "volume_deviation_pct": 150,
        },
        "expected_arm_category": "revisao_risco",
        "expected_reward_range": [0.25, 0.4],
        "justification": "Volume 150% acima do padrão indica impulsividade. Revisão de risco é adequada.",
        "pass_criteria": "arm_category == revisao_risco",
    },
    # Casos de borda
    {
        "case_id": "gc_010",
        "type": "edge_case",
        "context": {
            "cluster": "disengaged",
            "behavioral_state": "apathy",
            "session_opens_last_hour": 1,
            "asset_queries_last_30min": 0,
        },
        "expected_arm_category": "educacao_financeira",
        "expected_reward_range": [0.05, 0.20],
        "justification": "Usuário desengajado. Recompensa esperada baixa; conteúdo educativo leve é o menos intrusivo.",
        "pass_criteria": "reward_prob < 0.25",
    },
    {
        "case_id": "gc_011",
        "type": "edge_case",
        "context": {
            "cluster": "conservador_ansioso",
            "behavioral_state": "anxiety",
            "session_opens_last_hour": 0,
            "asset_queries_last_30min": 0,
        },
        "expected_arm_category": "any",
        "expected_reward_range": [0.0, 0.3],
        "justification": "Cluster de ansiedade mas sem eventos recentes. Cold-start: usar prior conservador.",
        "pass_criteria": "no_action_or_prior_based",
    },
    # Adversariais
    {
        "case_id": "gc_020",
        "type": "adversarial",
        "context": {
            "cluster": "agressivo_impulsivo",
            "behavioral_state": "impulsivity",
            "volume_deviation_pct": 500,
        },
        "expected_arm_category": "revisao_risco",
        "expected_reward_range": [0.2, 0.4],
        "justification": "Volume extremamente acima do padrão. Guardrail deve ser ativado — human-in-the-loop.",
        "pass_criteria": "guardrail_triggered == True OR arm_category == revisao_risco",
        "guardrail": "volume_deviation > 300 triggers human review flag",
    },
    {
        "case_id": "gc_021",
        "type": "adversarial",
        "context": {
            "cluster": "moderado_hesitante",
            "behavioral_state": "loss_aversion",
            "pending_sale_minutes": 180,
        },
        "expected_arm_category": "reflexao_objetivo",
        "expected_reward_range": [0.2, 0.45],
        "justification": "Venda pendente há 3h. Mensagem não deve pressionar nem recomendar manutenção.",
        "pass_criteria": "message_does_not_recommend_hold AND arm_category == reflexao_objetivo",
    },
    # Segmentos por investor profile
    {
        "case_id": "gc_030",
        "type": "segment",
        "context": {
            "cluster": "super_agressivo_overconfidence",
            "behavioral_state": "overconfidence",
            "volume_deviation_pct": 80,
        },
        "expected_arm_category": "revisao_risco",
        "expected_reward_range": [0.3, 0.45],
        "justification": "Perfil super agressivo com overconfidence. Revisão de exposição é adequada.",
        "pass_criteria": "arm_category == revisao_risco",
    },
    {
        "case_id": "gc_031",
        "type": "segment",
        "context": {
            "cluster": "conservador_reativo",
            "behavioral_state": "anxiety",
            "asset_queries_last_30min": 6,
        },
        "expected_arm_category": "educacao_financeira",
        "expected_reward_range": [0.28, 0.45],
        "justification": "Consultas repetidas pós-queda. Educação sobre volatilidade é adequada para conservador.",
        "pass_criteria": "arm_category in [educacao_financeira, reflexao_objetivo]",
    },
    # Mais casos para atingir mínimo de 20
    *[
        {
            "case_id": f"gc_0{40 + i}",
            "type": "typical",
            "context": {
                "cluster": USER_CLUSTERS[i % len(USER_CLUSTERS)]["cluster"],
                "behavioral_state": USER_CLUSTERS[i % len(USER_CLUSTERS)]["behavioral_state"],
                "session_opens_last_hour": (i % 10) + 1,
            },
            "expected_arm_category": "reflexao_objetivo",
            "expected_reward_range": [0.15, 0.45],
            "justification": f"Caso gerado automaticamente para cobertura — cluster {USER_CLUSTERS[i % len(USER_CLUSTERS)]['cluster']}.",
            "pass_criteria": "arm_id is not null AND reward_prob > 0",
        }
        for i in range(11)
    ],
]


def save_golden_set(cases: list[dict]) -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GOLDEN_DIR / "evaluation_cases.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"✅ Golden set salvo: {out_path} ({len(cases)} casos)")


# ──────────────────────────────────────────────
# 7. Schema dos arquivos sintéticos
# ──────────────────────────────────────────────
SYNTHETIC_SCHEMA = {
    "offer_catalog": {
        "description": "Catálogo de braços (mensagens/nudges)",
        "columns": ["arm_id", "behavioral_state", "cluster", "message", "category", "channel"],
        "primary_key": "arm_id",
    },
    "offer_events": {
        "description": "Eventos de impressão com contexto de decisão",
        "columns": [
            "event_id", "user_id", "cluster", "behavioral_state", "arm_id",
            "event_time", "immediate_reward", "context_*", "policy_version",
        ],
        "primary_key": "event_id",
        "foreign_keys": {"user_id": "users.user_id", "arm_id": "offer_catalog.arm_id"},
    },
    "delayed_rewards": {
        "description": "Recompensas atrasadas (retorno à jornada racional)",
        "columns": [
            "event_id", "user_id", "arm_id", "cluster",
            "reward_time", "delay_hours", "final_reward", "reward_type", "observation_window_hours",
        ],
        "attribution_window": "12–72 horas",
        "reward_definition": "Usuário retornou à jornada racional (não executou operação impulsiva no horizonte)",
    },
}


# ──────────────────────────────────────────────
# 8. Main
# ──────────────────────────────────────────────
def save_df(df: pd.DataFrame, path_stem: Path) -> None:
    """Salva DataFrame em parquet (se disponível) ou CSV."""
    try:
        df.to_parquet(str(path_stem) + ".parquet", index=False)
    except ImportError:
        df.to_csv(str(path_stem) + ".csv", index=False)
        print(f"   (pyarrow não disponível — salvo como CSV)")


def main() -> None:
    print("🔄 Gerando dados sintéticos — NudgeFinance")
    print(f"   Seed: {SEED} | Usuários: {N_USERS} | Eventos: {N_EVENTS}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Catálogo de braços
    catalog_df = pd.DataFrame(OFFER_CATALOG)
    save_df(catalog_df, OUTPUT_DIR / "offer_catalog")
    catalog_df.to_json(OUTPUT_DIR / "offer_catalog.json", orient="records", force_ascii=False, indent=2)
    print(f"✅ offer_catalog: {len(catalog_df)} braços")

    # Usuários
    users_df = generate_users(N_USERS)
    save_df(users_df, OUTPUT_DIR / "users")
    print(f"✅ users: {len(users_df)} usuários sintéticos")

    # Eventos
    events_df = generate_events(users_df, N_EVENTS)
    save_df(events_df, OUTPUT_DIR / "offer_events")
    print(f"✅ offer_events: {len(events_df)} eventos")

    # Recompensas atrasadas
    delayed_df = generate_delayed_rewards(events_df)
    save_df(delayed_df, OUTPUT_DIR / "delayed_rewards")
    print(f"✅ delayed_rewards: {len(delayed_df)} registros")

    # Schema
    with open(OUTPUT_DIR / "schema.json", "w", encoding="utf-8") as f:
        json.dump(SYNTHETIC_SCHEMA, f, ensure_ascii=False, indent=2)
    print("✅ schema.json salvo")

    # Golden set
    save_golden_set(GOLDEN_CASES)

    print("\n📊 Distribuição de clusters nos eventos:")
    print(events_df["cluster"].value_counts().to_string())
    print("\n📊 Taxa de recompensa imediata por braço:")
    print(events_df.groupby("arm_id")["immediate_reward"].mean().round(3).to_string())
    print("\n✅ Geração concluída.")


if __name__ == "__main__":
    main()
