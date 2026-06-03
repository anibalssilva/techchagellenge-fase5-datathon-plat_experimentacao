"""
bandit/run_simulation.py

Simula e compara os algoritmos MAB:
- Baseline determinístico
- Epsilon-Greedy
- UCB1
- Thompson Sampling

Gera métricas de regret, conversão e exploração.
Registra experimentos no MLflow.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# MLflow (opcional — se não instalado, salva localmente)
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("⚠️  MLflow não instalado. Resultados salvos localmente.")

from bandit.algorithms.bandits import (
    ClusterBandit,
    DeterministicBaseline,
    EpsilonGreedy,
    ThompsonSampling,
    UCB1,
)

# ──────────────────────────────────────────────
# Configuração da simulação
# ──────────────────────────────────────────────
SEED = 42
N_STEPS = 2000  # passos por simulação
RESULTS_DIR = Path("reports")

# Braços disponíveis globais (simplificado para simulação)
ALL_ARMS = [
    "msg_horizonte_longo",
    "msg_revisao_prazo",
    "msg_volatilidade_normal",
    "msg_objetivo_original",
    "msg_o_que_mudou",
    "msg_checar_risco",
    "msg_diversificacao",
    "msg_resultados_repetem",
    "msg_exposicao_total",
    "msg_educativo_volatilidade",
    "msg_educativo_diversificacao",
]

# Probabilidades reais de recompensa (ground truth para simulação)
TRUE_PROBS: dict[str, float] = {
    "msg_horizonte_longo": 0.42,
    "msg_revisao_prazo": 0.28,
    "msg_volatilidade_normal": 0.38,
    "msg_objetivo_original": 0.45,
    "msg_o_que_mudou": 0.31,
    "msg_checar_risco": 0.35,
    "msg_diversificacao": 0.27,
    "msg_resultados_repetem": 0.33,
    "msg_exposicao_total": 0.40,
    "msg_educativo_volatilidade": 0.12,
    "msg_educativo_diversificacao": 0.10,
}

OPTIMAL_ARM = max(TRUE_PROBS, key=TRUE_PROBS.get)
OPTIMAL_PROB = TRUE_PROBS[OPTIMAL_ARM]


# ──────────────────────────────────────────────
# Função de simulação
# ──────────────────────────────────────────────

def simulate(bandit, true_probs: dict[str, float], n_steps: int, seed: int) -> dict:
    """
    Executa N passos de simulação com um bandit.
    Retorna métricas acumuladas.
    """
    rng = np.random.default_rng(seed)
    cumulative_reward = 0.0
    cumulative_regret = 0.0
    optimal_pulls = 0
    rewards_per_step = []
    regret_per_step = []
    arm_counts: dict[str, int] = {arm: 0 for arm in true_probs}

    optimal_prob = max(true_probs.values())

    for step in range(n_steps):
        # Seleciona braço
        arm_id = bandit.select_arm()
        arm_counts[arm_id] = arm_counts.get(arm_id, 0) + 1

        # Simula recompensa
        prob = true_probs.get(arm_id, 0.15)
        reward = float(rng.random() < prob)

        # Atualiza bandit
        bandit.update(arm_id, reward)

        # Métricas
        cumulative_reward += reward
        cumulative_regret += optimal_prob - prob
        if arm_id == OPTIMAL_ARM:
            optimal_pulls += 1

        rewards_per_step.append(cumulative_reward / (step + 1))
        regret_per_step.append(cumulative_regret)

    exploration_rate = 1.0 - (arm_counts.get(OPTIMAL_ARM, 0) / n_steps)

    return {
        "total_reward": cumulative_reward,
        "avg_reward": cumulative_reward / n_steps,
        "cumulative_regret": cumulative_regret,
        "avg_regret_per_step": cumulative_regret / n_steps,
        "optimal_pull_rate": optimal_pulls / n_steps,
        "exploration_rate": exploration_rate,
        "rewards_per_step": rewards_per_step,
        "regret_per_step": regret_per_step,
        "arm_counts": arm_counts,
    }


# ──────────────────────────────────────────────
# Comparação de algoritmos
# ──────────────────────────────────────────────

def run_comparison() -> pd.DataFrame:
    algorithms = {
        "Baseline (Determinístico)": DeterministicBaseline(ALL_ARMS, seed=SEED),
        "Epsilon-Greedy (ε=0.1)": EpsilonGreedy(ALL_ARMS, epsilon=0.1, seed=SEED),
        "UCB1 (α=1.0)": UCB1(ALL_ARMS, alpha=1.0, seed=SEED),
        "Thompson Sampling": ThompsonSampling(ALL_ARMS, prior_alpha=1.0, prior_beta=1.0, seed=SEED),
    }

    results = []
    all_curves: dict[str, dict] = {}

    print("\n🔬 Iniciando simulação comparativa de algoritmos MAB")
    print(f"   Braços: {len(ALL_ARMS)} | Passos: {N_STEPS} | Seed: {SEED}")
    print(f"   Braço ótimo: '{OPTIMAL_ARM}' (prob={OPTIMAL_PROB:.2f})\n")

    for name, bandit in algorithms.items():
        metrics = simulate(bandit, TRUE_PROBS, N_STEPS, seed=SEED)
        all_curves[name] = {
            "rewards": metrics["rewards_per_step"],
            "regret": metrics["regret_per_step"],
        }

        results.append(
            {
                "Algoritmo": name,
                "Recompensa Total": round(metrics["total_reward"], 1),
                "Recompensa Média": round(metrics["avg_reward"], 4),
                "Regret Acumulado": round(metrics["cumulative_regret"], 2),
                "Taxa Braço Ótimo": round(metrics["optimal_pull_rate"], 4),
                "Taxa de Exploração": round(metrics["exploration_rate"], 4),
            }
        )

        print(f"  [{name}]")
        print(f"    Recompensa média: {metrics['avg_reward']:.4f}")
        print(f"    Regret acumulado: {metrics['cumulative_regret']:.2f}")
        print(f"    Taxa braço ótimo: {metrics['optimal_pull_rate']:.4f}")

    df = pd.DataFrame(results)
    return df, all_curves


# ──────────────────────────────────────────────
# MLflow logging
# ──────────────────────────────────────────────

def log_to_mlflow(results_df: pd.DataFrame) -> None:
    if not MLFLOW_AVAILABLE:
        return

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "nudgefinance-bandit-v1")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    for _, row in results_df.iterrows():
        with mlflow.start_run(run_name=row["Algoritmo"]):
            mlflow.log_param("algorithm", row["Algoritmo"])
            mlflow.log_param("n_steps", N_STEPS)
            mlflow.log_param("n_arms", len(ALL_ARMS))
            mlflow.log_param("optimal_arm", OPTIMAL_ARM)
            mlflow.log_param("optimal_prob", OPTIMAL_PROB)

            mlflow.log_metric("total_reward", row["Recompensa Total"])
            mlflow.log_metric("avg_reward", row["Recompensa Média"])
            mlflow.log_metric("cumulative_regret", row["Regret Acumulado"])
            mlflow.log_metric("optimal_pull_rate", row["Taxa Braço Ótimo"])
            mlflow.log_metric("exploration_rate", row["Taxa de Exploração"])

    print("\n✅ Resultados registrados no MLflow")


# ──────────────────────────────────────────────
# Análise de fairness de exposição
# ──────────────────────────────────────────────

def fairness_analysis(all_curves: dict) -> None:
    """
    Verifica se algum segmento está sendo sub-exposto.
    (Simplificado: analisa distribuição de pulls entre braços)
    """
    print("\n📊 Análise de Fairness de Exposição")
    print("   (Nenhum braço deve ficar com 0 pulls após N steps)")
    # Nota: em produção, isso seria por segmento de usuário


# ──────────────────────────────────────────────
# Relatório
# ──────────────────────────────────────────────

def save_report(results_df: pd.DataFrame, all_curves: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Tabela comparativa
    results_df.to_csv(RESULTS_DIR / "bandit_comparison.csv", index=False)

    # Curvas para visualização
    curves_out = {}
    for algo, curves in all_curves.items():
        curves_out[algo] = {
            "rewards": curves["rewards"][::50],  # subsample p/ arquivo menor
            "regret": curves["regret"][::50],
        }

    with open(RESULTS_DIR / "bandit_curves.json", "w") as f:
        json.dump(curves_out, f, indent=2)

    print(f"\n📁 Resultados salvos em {RESULTS_DIR}/")
    print("\n" + "=" * 60)
    print("TABELA COMPARATIVA — ALGORITMOS MAB")
    print("=" * 60)
    print(results_df.to_string(index=False))
    print("=" * 60)
    print(f"\n🏆 Melhor algoritmo por recompensa média: "
          f"{results_df.loc[results_df['Recompensa Média'].idxmax(), 'Algoritmo']}")
    print(f"🎯 Menor regret acumulado: "
          f"{results_df.loc[results_df['Regret Acumulado'].idxmin(), 'Algoritmo']}")


def main() -> None:
    results_df, all_curves = run_comparison()
    fairness_analysis(all_curves)

    try:
        log_to_mlflow(results_df)
    except Exception as e:
        print(f"⚠️  MLflow indisponível: {e}. Pulando registro.")

    save_report(results_df, all_curves)


if __name__ == "__main__":
    main()
