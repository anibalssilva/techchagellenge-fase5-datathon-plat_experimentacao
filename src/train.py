"""
NudgeFinance — Etapa 3 (Baseline vs Adaptativo) + Etapa 7 (MLflow).

Executa a avaliação off-policy por replay sobre a base Kaggle preparada,
compara Baseline determinístico, Epsilon-Greedy, UCB1 e Thompson Sampling,
registra parâmetros e métricas no MLflow (local, ./mlruns) e persiste o
posterior do Thompson Sampling em models/policy.json para a API (Etapa 5).

Uso:
    python -m src.train
    mlflow ui   # para inspecionar os experimentos em http://127.0.0.1:5000
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.bandits import (UCB1, Baseline, EpsilonGreedy, ThompsonSampling,
                         replay_evaluation)
from src.prepare_data import ARM_NAMES, load_dataset, prepare

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

try:
    import mlflow
    MLFLOW_OK = True
except ImportError:  # permite smoke-test sem MLflow instalado
    MLFLOW_OK = False


# Regra fixa institucional (legado pré-personalização): ligar por telefone
# fixo na segunda-feira — exemplo direto do enunciado ("oferecer sempre o
# mesmo produto"/abordagem). É o contrafactual do que a instituição fazia
# antes da experimentação adaptativa.
LEGACY_RULE = "telephone|mon"


def run(seed: int = 42, epsilon: float = 0.1, ucb_c: float = 1.0,
        alpha0: float = 1.0, beta0: float = 1.0, n_seeds: int = 5) -> dict:
    df = prepare(load_dataset())
    n_arms = len(ARM_NAMES)
    fixed_arm = ARM_NAMES.index(LEGACY_RULE)

    def build_policies(s: int) -> dict:
        return {
            "baseline": Baseline(n_arms, fixed_arm=fixed_arm, arm_names=ARM_NAMES, seed=s),
            "epsilon_greedy": EpsilonGreedy(n_arms, epsilon=epsilon, arm_names=ARM_NAMES, seed=s),
            "ucb1": UCB1(n_arms, c=ucb_c, arm_names=ARM_NAMES, seed=s),
            "thompson_sampling": ThompsonSampling(n_arms, alpha0=alpha0, beta0=beta0,
                                                  arm_names=ARM_NAMES, seed=s),
        }

    params = {
        "n_arms": n_arms, "n_events": len(df), "n_seeds": n_seeds,
        "baseline_fixed_arm": LEGACY_RULE,
        "epsilon": epsilon, "ucb_c": ucb_c,
        "ts_prior_alpha0": alpha0, "ts_prior_beta0": beta0,
        "eval_method": "offline_replay",
        "dataset": "kaggle:henriqueyamahata/bank-marketing",
        "leakage_dropped": "duration",
    }

    # Avaliação em múltiplas seeds (replay é estocástico) e média das taxas.
    acc: dict[str, list] = {}
    last_policies = None
    for s in range(seed, seed + n_seeds):
        shuffled = df.sample(frac=1.0, random_state=s).reset_index(drop=True)
        logged_arms = shuffled["logged_arm"].to_numpy()
        rewards = shuffled["reward"].to_numpy()
        pols = build_policies(s)
        for name, policy in pols.items():
            res = replay_evaluation(policy, logged_arms, rewards)
            acc.setdefault(name, []).append(res)
        last_policies = pols

    results = {}
    for name, runs in acc.items():
        rates = [r["conversion_rate"] for r in runs]
        results[name] = {
            "conversion_rate": round(float(np.mean(rates)), 4),
            "conversion_rate_std": round(float(np.std(rates)), 4),
            "matched_events": int(np.mean([r["matched_events"] for r in runs])),
        }
        print(f"{name:<18} conversao={results[name]['conversion_rate']:.4f} "
              f"± {results[name]['conversion_rate_std']:.4f} "
              f"(eventos casados médios={results[name]['matched_events']})")
    policies = last_policies

    uplift = results["thompson_sampling"]["conversion_rate"] - \
        results["baseline"]["conversion_rate"]
    print(f"\nUplift Thompson vs Baseline: {uplift:+.4f} "
          f"({uplift / max(results['baseline']['conversion_rate'], 1e-9):+.1%} relativo)")

    # ----- Etapa 7: tracking MLflow -----
    # O tracking é observabilidade, não pré-requisito da política: versões
    # recentes do MLflow recusam o backend de arquivos (./mlruns) e o ambiente
    # de deploy é efêmero, então uma falha aqui não pode derrubar o treino.
    if MLFLOW_OK:
        try:
            mlflow.set_tracking_uri("file:" + str(Path(__file__).resolve().parents[1] / "mlruns"))
            mlflow.set_experiment("nudgefinance-datathon")
            with mlflow.start_run(run_name="replay_comparison"):
                mlflow.log_params(params)
                for name, res in results.items():
                    mlflow.log_metric(f"{name}_conversion_rate", res["conversion_rate"])
                    mlflow.log_metric(f"{name}_matched_events", res["matched_events"])
                mlflow.log_metric("uplift_ts_vs_baseline", uplift)
            print("Métricas registradas no MLflow (./mlruns). Rode `mlflow ui` para ver.")
        except Exception as exc:  # noqa: BLE001 — tracking é best-effort
            print(f"[aviso] MLflow indisponível ({exc.__class__.__name__}: {exc}) — "
                  "métricas não registradas; treino segue normalmente.")
    else:
        print("[aviso] mlflow não instalado — métricas não registradas.")

    # ----- persiste política aprendida para a API (Etapa 5) -----
    MODELS_DIR.mkdir(exist_ok=True)
    snapshot = policies["thompson_sampling"].snapshot()
    snapshot["params"] = params
    snapshot["metrics"] = {k: v["conversion_rate"] for k, v in results.items()}
    (MODELS_DIR / "policy.json").write_text(json.dumps(snapshot, indent=2))
    print(f"Política salva em {MODELS_DIR / 'policy.json'}")

    return {"params": params, "results": results, "uplift": uplift}


if __name__ == "__main__":
    run()
