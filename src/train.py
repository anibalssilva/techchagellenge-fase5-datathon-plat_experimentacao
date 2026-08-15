"""
NudgeFinance — Etapa 3 (baseline vs. adaptativo) + Etapa 7 (MLflow).

Treina uma política por (algoritmo × segmento) sobre a base Kaggle, avalia por
offline replay, registra parâmetros e métricas no MLflow e persiste os
posteriors em models/policies.json para consumo pela API (Etapa 5) e pela
plataforma de experimentação.

Baseline: a REGRA FIXA legada — abordar todo mundo por telefone fixo na
segunda-feira, sem personalização. É o contrafactual honesto (o que a
instituição fazia antes), e não um guloso que já observou o log inteiro:
comparar o adaptativo contra um guloso mede apenas o custo da exploração num
ambiente estacionário, o que não é a pergunta de negócio.

Uso:
    python -m src.train
    mlflow ui   # http://127.0.0.1:5000
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.bandits import (UCB1, Baseline, EpsilonGreedy, LinearThompsonSampling,
                         LinUCB, SegmentedBandit, ThompsonSampling,
                         replay_evaluation, replay_evaluation_contextual,
                         replay_evaluation_segmented)
from src.features import DIM, encode_frame, feature_names
from src.prepare_data import ARM_NAMES, load_dataset, prepare
from src.segments import (MIN_SEGMENT_EVENTS, assign_segments, describe_segments,
                          segment_catalog)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

try:
    import mlflow
    MLFLOW_OK = True
except ImportError:
    MLFLOW_OK = False

# Regra fixa institucional pré-personalização.
LEGACY_RULE = "telephone|mon"

POLICIES = {
    "thompson_sampling": (ThompsonSampling, {"alpha0": 1.0, "beta0": 1.0}),
    "epsilon_greedy": (EpsilonGreedy, {"epsilon": 0.1}),
    "ucb1": (UCB1, {"c": 1.0}),
}

# Políticas contextuais: usam TODAS as variáveis do cliente como vetor de
# features (idade, profissão, estado civil, escolaridade, resultado anterior,
# histórico de contatos), em vez de uma célula por combinação. Hiperparâmetros
# escolhidos por varredura sobre o replay — ver nota sobre exploração no README.
CONTEXTUAL_POLICIES = {
    "linucb": (LinUCB, {"alpha": 0.05, "lambda_": 10.0}),
    "thompson_contextual": (LinearThompsonSampling, {"v": 0.02, "lambda_": 10.0}),
}

N_SEEDS = 5
SEED = 42

# Força do prior hierárquico, em pseudo-observações por braço. Um segmento
# precisa acumular evidência da ordem de KAPPA para se afastar da política
# global. Calibrado contra o volume por célula: com ~4.100 eventos casados e
# 24 segmentos × 10 braços, a célula mediana tem poucas dezenas de observações,
# então um prior fraco deixaria o posterior dominado por ruído amostral.
KAPPA_PRIOR = 40.0


def _prior_global(df, n_arms: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Posterior global (todos os segmentos juntos) convertido em prior por braço.

    Primeiro estágio do shrinkage hierárquico: estima a taxa de conversão de
    cada braço sobre o log inteiro e devolve Beta(kappa·p, kappa·(1-p)). Um
    segmento sem dados próprios decide exatamente como a política global; um
    segmento com evidência suficiente sobrepõe esse prior.
    """
    emb = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    g = ThompsonSampling(n_arms, arm_names=ARM_NAMES, seed=seed)
    replay_evaluation(g, emb["logged_arm"].to_numpy(), emb["reward"].to_numpy())
    p = np.clip(g.estimated_means, 1e-3, 1 - 1e-3)
    return KAPPA_PRIOR * p, KAPPA_PRIOR * (1 - p)


def run(seed: int = SEED, n_seeds: int = N_SEEDS) -> dict:
    df = assign_segments(prepare(load_dataset()))
    segmentos = segment_catalog(df)
    n_arms = len(ARM_NAMES)
    fixed_arm = ARM_NAMES.index(LEGACY_RULE)
    fonte = df.attrs.get("source", "kaggle")

    print(f"Fonte: {fonte} | eventos: {len(df):,}".replace(",", "."))
    print(f"Braços: {n_arms} | segmentos treinados: {len(segmentos)}")
    print(f"Regra fixa (baseline): {LEGACY_RULE}\n")

    params = {
        "n_arms": n_arms,
        "n_events": len(df),
        "n_segments": len(segmentos),
        "n_seeds": n_seeds,
        "baseline_fixed_arm": LEGACY_RULE,
        "epsilon": POLICIES["epsilon_greedy"][1]["epsilon"],
        "ucb_c": POLICIES["ucb1"][1]["c"],
        "ts_prior_alpha0": POLICIES["thompson_sampling"][1]["alpha0"],
        "ts_prior_beta0": POLICIES["thompson_sampling"][1]["beta0"],
        "min_segment_events": MIN_SEGMENT_EVENTS,
        "context_dim": DIM,
        "linucb_alpha": CONTEXTUAL_POLICIES["linucb"][1]["alpha"],
        "linucb_lambda": CONTEXTUAL_POLICIES["linucb"][1]["lambda_"],
        "ts_contextual_v": CONTEXTUAL_POLICIES["thompson_contextual"][1]["v"],
        "eval_method": "offline_replay_segmented_and_contextual",
        "dataset": "kaggle:henriqueyamahata/bank-marketing",
        "dataset_source": fonte,
        "leakage_dropped": "duration",
    }

    resultados: dict[str, dict] = {}
    ultimos: dict[str, SegmentedBandit] = {}

    for nome, (cls, kwargs) in POLICIES.items():
        taxas, casados = [], []
        for s in range(seed, seed + n_seeds):
            emb = df.sample(frac=1.0, random_state=s).reset_index(drop=True)
            kw = dict(kwargs)
            if cls is ThompsonSampling:
                # Shrinkage hierárquico: prior de cada segmento = posterior
                # global. Só o TS tem posterior explícito para receber isso.
                a0, b0 = _prior_global(df, n_arms, s)
                kw.update(alpha0=a0, beta0=b0)
            sb = SegmentedBandit(segmentos, n_arms, cls,
                                 arm_names=ARM_NAMES, seed=s, **kw)
            r = replay_evaluation_segmented(
                sb, emb["segment_effective"].to_numpy(),
                emb["logged_arm"].to_numpy(), emb["reward"].to_numpy(),
            )
            taxas.append(r["conversion_rate"])
            casados.append(r["matched_events"])
            ultimos[nome] = sb
        resultados[nome] = _agrega(taxas, casados)

    # ── Políticas contextuais: todas as variáveis como vetor de features ──
    X_all = encode_frame(df)
    contextuais: dict[str, object] = {}
    for nome, (cls, kwargs) in CONTEXTUAL_POLICIES.items():
        taxas, casados = [], []
        for s in range(seed, seed + n_seeds):
            idx = df.sample(frac=1.0, random_state=s).index.to_numpy()
            emb = df.loc[idx]
            pol = cls(n_arms, DIM, arm_names=ARM_NAMES, seed=s, **kwargs)
            r = replay_evaluation_contextual(
                pol, X_all[idx], emb["logged_arm"].to_numpy(),
                emb["reward"].to_numpy(),
            )
            taxas.append(r["conversion_rate"])
            casados.append(r["matched_events"])
            contextuais[nome] = pol
        resultados[nome] = _agrega(taxas, casados)

    # Baseline: regra fixa, sem segmentação (não personaliza por definição).
    taxas, casados = [], []
    for s in range(seed, seed + n_seeds):
        emb = df.sample(frac=1.0, random_state=s).reset_index(drop=True)
        b = Baseline(n_arms, fixed_arm=fixed_arm, arm_names=ARM_NAMES, seed=s)
        r = replay_evaluation(b, emb["logged_arm"].to_numpy(),
                              emb["reward"].to_numpy())
        taxas.append(r["conversion_rate"])
        casados.append(r["matched_events"])
    resultados["baseline"] = _agrega(taxas, casados)

    for nome, r in resultados.items():
        print(f"{nome:<20} conversao={r['conversion_rate']:.4f} "
              f"± {r['conversion_rate_std']:.4f} "
              f"(eventos casados médios={r['matched_events']})")

    base = resultados["baseline"]["conversion_rate"]
    ts = resultados["thompson_sampling"]["conversion_rate"]
    uplift = ts - base
    rel = uplift / max(base, 1e-9)
    print(f"\nUplift Thompson vs. regra fixa: {uplift:+.4f} ({rel:+.1%} relativo)")

    if ts <= base:
        print("\n[ATENÇÃO] O adaptativo NÃO superou o baseline. "
              "A Etapa 3 do desafio exige que supere — investigar antes de seguir.")

    # ----- persiste as políticas para a API e a plataforma -----
    # Antes do MLflow: a política é o entregável, o tracking é observabilidade.
    MODELS_DIR.mkdir(exist_ok=True)
    saida = {
        "schema_version": "2.0.0",
        "arm_names": ARM_NAMES,
        "segments": segmentos,
        "params": params,
        "metrics": {k: v["conversion_rate"] for k, v in resultados.items()},
        "metrics_full": resultados,
        "uplift_ts_vs_baseline": round(uplift, 4),
        "uplift_ts_vs_baseline_rel": round(rel, 4),
        "segment_profile": describe_segments(df).to_dict("records"),
        # Taxa global por braço + força do prior: usadas no serving para
        # encolher a estimativa de QUALQUER política em células rasas.
        # `_prior_global` devolve (κ·p, κ·(1−p)); aqui guardamos p.
        "global_arm_rates": (_prior_global(df, n_arms, seed)[0] / KAPPA_PRIOR
                             ).round(6).tolist(),
        "kappa_prior": KAPPA_PRIOR,
        "policies": {n: sb.snapshot() for n, sb in ultimos.items()},
        "contextual_policies": {n: p.snapshot() for n, p in contextuais.items()},
        "feature_names": feature_names(),
        "baseline": {"policy": "Baseline", "fixed_arm": LEGACY_RULE},
    }
    (MODELS_DIR / "policies.json").write_text(
        json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Políticas salvas em {MODELS_DIR / 'policies.json'}")

    # ----- Etapa 7: MLflow (best-effort; não é pré-requisito do treino) -----
    if MLFLOW_OK:
        try:
            # Backend sqlite, não file store: a partir do MLflow 3.x o backend
            # de arquivos ('./mlruns') entrou em modo de manutenção e recusa
            # escrita. `mlflow ui --backend-store-uri sqlite:///mlflow.db`
            # abre estes mesmos runs.
            mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
            mlflow.set_experiment("nudgefinance-datathon")
            with mlflow.start_run(run_name="replay_segmentado"):
                mlflow.log_params(params)
                for nome, r in resultados.items():
                    mlflow.log_metric(f"{nome}_conversion_rate", r["conversion_rate"])
                    mlflow.log_metric(f"{nome}_conversion_std", r["conversion_rate_std"])
                    mlflow.log_metric(f"{nome}_matched_events", r["matched_events"])
                mlflow.log_metric("uplift_ts_vs_baseline", uplift)
                mlflow.log_metric("uplift_ts_vs_baseline_rel", rel)
                mlflow.log_artifact(str(MODELS_DIR / "policies.json"))
            print("Métricas registradas no MLflow (mlflow.db). "
                  "Veja com: mlflow ui --backend-store-uri sqlite:///mlflow.db")
        except Exception as exc:  # noqa: BLE001 — tracking é observabilidade
            print(f"[aviso] MLflow indisponível ({exc.__class__.__name__}) — "
                  "métricas não registradas; treino segue normalmente.")
    else:
        print("[aviso] mlflow não instalado — métricas não registradas.")

    _imprime_grade(saida, segmentos)
    return saida


def _agrega(taxas: list[float], casados: list[int]) -> dict:
    media = float(np.mean(taxas))
    return {
        "conversion_rate": round(media, 4),
        "conversion_rate_std": round(float(np.std(taxas)), 4),
        "matched_events": int(np.mean(casados)),
    }


def _imprime_grade(saida: dict, segmentos: list[str]) -> None:
    """Grade segmento × política — a evidência visual de que o contexto age."""
    print("\nMelhor braço por segmento × política:")
    algos = list(saida["policies"])
    larg = max(len(s) for s in segmentos) + 2
    print(" " * larg + "".join(f"{a:<20}" for a in algos))
    for seg in segmentos:
        linha = f"{seg:<{larg}}"
        for a in algos:
            snap = saida["policies"][a]["segments"][seg]
            melhor = int(np.argmax(snap["estimated_means"]))
            linha += f"{snap['arm_names'][melhor]:<20}"
        print(linha)


if __name__ == "__main__":
    run()
