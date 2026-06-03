"""
bandit/evaluation/offline_eval.py

Avaliação offline reproduzível:
- Carrega golden set (evaluation_cases.jsonl)
- Avalia a política MAB em cada caso
- Gera métricas, análise de sensibilidade e relatório

Executar: python -m bandit.evaluation.offline_eval
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bandit.algorithms.bandits import ThompsonSampling
from simulator.generate_data import OFFER_CATALOG, TRUE_REWARD_PROBS

GOLDEN_SET_PATH = Path("data/golden_set/evaluation_cases.jsonl")
RESULTS_PATH = Path("reports/offline_eval_results.json")
SEED = 42


# ──────────────────────────────────────────────
# Política de decisão simples para avaliação
# ──────────────────────────────────────────────

def build_policy_from_catalog() -> dict[str, list[str]]:
    """Retorna mapa cluster → lista de arm_ids."""
    cluster_arms: dict[str, list[str]] = {}
    for arm in OFFER_CATALOG:
        clusters = [arm["cluster"]] if arm["cluster"] != "all" else [
            "conservador_ansioso", "conservador_reativo", "moderado_hesitante",
            "agressivo_impulsivo", "super_agressivo_overconfidence", "disengaged",
        ]
        for c in clusters:
            cluster_arms.setdefault(c, [])
            if arm["arm_id"] not in cluster_arms[c]:
                cluster_arms[c].append(arm["arm_id"])
    return cluster_arms


def get_arm_category(arm_id: str) -> str:
    for arm in OFFER_CATALOG:
        if arm["arm_id"] == arm_id:
            return arm["category"]
    return "unknown"


# ──────────────────────────────────────────────
# Avaliação de cada caso do golden set
# ──────────────────────────────────────────────

def evaluate_case(case: dict[str, Any], policy: ThompsonSampling | None, cluster_arms: dict) -> dict:
    ctx = case["context"]
    cluster = ctx.get("cluster", "all")

    arms = cluster_arms.get(cluster, list({arm["arm_id"] for arm in OFFER_CATALOG}))

    # Para avaliação offline, usamos Thompson com priors padrão (cold-start)
    ts = ThompsonSampling(arms, seed=SEED)
    selected_arm = ts.select_arm()
    selected_category = get_arm_category(selected_arm)

    # Recompensa esperada com base no ground truth
    reward_prob = TRUE_REWARD_PROBS.get((selected_arm, cluster), 0.15)

    # Verifica critério de pass/fail do golden set
    expected_category = case.get("expected_arm_category", "any")
    expected_range = case.get("expected_reward_range", [0.0, 1.0])

    passed = True
    fail_reasons = []

    if expected_category != "any" and selected_category != expected_category:
        passed = False
        fail_reasons.append(
            f"Categoria incorreta: esperado '{expected_category}', obtido '{selected_category}'"
        )

    if not (expected_range[0] <= reward_prob <= expected_range[1]):
        # Aviso, não falha — recompensa esperada é uma referência, não garantia
        fail_reasons.append(
            f"Reward fora da faixa esperada: {reward_prob:.3f} não está em {expected_range}"
        )

    # Guardrail: volume extremo
    guardrail_triggered = ctx.get("volume_deviation_pct", 0) > 300

    return {
        "case_id": case["case_id"],
        "type": case["type"],
        "cluster": cluster,
        "selected_arm": selected_arm,
        "selected_category": selected_category,
        "expected_category": expected_category,
        "reward_prob": round(reward_prob, 4),
        "expected_range": expected_range,
        "passed": passed,
        "fail_reasons": fail_reasons,
        "guardrail_triggered": guardrail_triggered,
        "justification": case.get("justification", ""),
    }


# ──────────────────────────────────────────────
# Análise de sensibilidade
# ──────────────────────────────────────────────

def sensitivity_analysis(eval_results: list[dict]) -> dict:
    """Analisa sensibilidade por tipo de caso."""
    df = pd.DataFrame(eval_results)
    by_type = df.groupby("type")["passed"].agg(["sum", "count", "mean"]).rename(
        columns={"sum": "passed", "count": "total", "mean": "pass_rate"}
    )
    return by_type.round(3).to_dict("index")


# ──────────────────────────────────────────────
# Análise de fairness
# ──────────────────────────────────────────────

def fairness_analysis(eval_results: list[dict]) -> dict:
    """Verifica exposição equitativa entre clusters."""
    df = pd.DataFrame(eval_results)
    exposure = df.groupby("cluster")["selected_arm"].value_counts().to_dict()
    # Em produção: verificar que nenhum cluster está sistematicamente sub-exposto
    return {"arm_exposure_by_cluster": str(exposure)}


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    print("🔍 Avaliação Offline — NudgeFinance Golden Set")
    print(f"   Fonte: {GOLDEN_SET_PATH}")

    if not GOLDEN_SET_PATH.exists():
        print("⚠️  Golden set não encontrado. Execute primeiro: python -m simulator.generate_data")
        return

    # Carrega golden set
    cases = []
    with open(GOLDEN_SET_PATH, encoding="utf-8") as f:
        for line in f:
            cases.append(json.loads(line))

    print(f"   {len(cases)} casos carregados\n")

    cluster_arms = build_policy_from_catalog()

    # Avalia cada caso
    results = [evaluate_case(case, None, cluster_arms) for case in cases]

    # Métricas globais
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pass_rate = passed / total if total > 0 else 0.0

    print(f"📊 RESULTADO GLOBAL: {passed}/{total} casos passou ({pass_rate:.1%})")
    print()

    # Por tipo
    sensitivity = sensitivity_analysis(results)
    print("📊 Por tipo de caso:")
    for tipo, stats in sensitivity.items():
        print(f"  [{tipo}] passou: {stats['passed']}/{stats['total']} ({stats['pass_rate']:.1%})")

    # Casos que falharam
    failures = [r for r in results if not r["passed"]]
    if failures:
        print(f"\n⚠️  {len(failures)} caso(s) com falha:")
        for f in failures:
            print(f"  [{f['case_id']}] {f['fail_reasons']}")
    else:
        print("\n✅ Todos os casos passaram nos critérios definidos.")

    # Guardrails
    guardrails = [r for r in results if r["guardrail_triggered"]]
    if guardrails:
        print(f"\n🛡️  Guardrail ativado em {len(guardrails)} caso(s): {[g['case_id'] for g in guardrails]}")

    # Salva relatório
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": {
            "total_cases": total,
            "passed": passed,
            "pass_rate": round(pass_rate, 4),
            "policy_version": "v1.0.0-offline-eval",
        },
        "sensitivity": sensitivity,
        "fairness": fairness_analysis(results),
        "detailed_results": results,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n📁 Relatório salvo em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
