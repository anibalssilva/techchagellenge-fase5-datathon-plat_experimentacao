"""
NudgeFinance — Preparação da base (Etapas 1 e 2).

Base factual: Bank Marketing (Kaggle, henriqueyamahata, CC BY 4.0)
  https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing
Arquivo esperado: data/bank-additional-full.csv (separador ';')

Decisões de preparação (documentadas para a banca):
  * A coluna `duration` é DESCARTADA — vazamento temporal: a duração da ligação
    só é conhecida após o contato, logo não pode alimentar a decisão.
  * Target: y ('yes'/'no') -> reward binária {1, 0} (conversão real da base).
  * Braços (arms): a decisão adaptativa é "COMO e QUANDO abordar o cliente" —
    combinação canal de contato (`contact`: cellular/telephone) × dia da semana
    (`day_of_week`: mon..fri) = 10 braços. Ambas as variáveis são acionáveis
    pela instituição e estão registradas no log histórico, o que viabiliza a
    avaliação off-policy por replay sem dados sintéticos.
  * Nenhum identificador, patrimônio, gênero ou raça é utilizado (a base não
    contém; mantemos minimização por construção).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "bank-additional-full.csv"
SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_bank_marketing.csv"

LEAKAGE_COLS = ["duration"]

CHANNELS = ["cellular", "telephone"]
DAYS = ["mon", "tue", "wed", "thu", "fri"]
ARM_NAMES = [f"{ch}|{d}" for ch in CHANNELS for d in DAYS]  # 10 braços


def arm_id(contact: str, day_of_week: str) -> int:
    """Mapeia (canal, dia) -> índice do braço."""
    return ARM_NAMES.index(f"{contact}|{day_of_week}")


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Carrega a base real do Kaggle; se ausente, usa a amostra local de
    demonstração (data/sample_bank_marketing.csv, gerada apenas para permitir
    execução offline do pipeline — NÃO usar para conclusões)."""
    path = path or DATA_PATH
    if Path(path).exists():
        df = pd.read_csv(path, sep=";")
        source = "kaggle"
    elif SAMPLE_PATH.exists():
        df = pd.read_csv(SAMPLE_PATH, sep=";")
        source = "sample"
    else:
        raise FileNotFoundError(
            f"Baixe 'bank-additional-full.csv' do Kaggle e salve em {DATA_PATH}"
        )
    df.attrs["source"] = source
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza mínima + criação de reward e braço logado."""
    df = df.copy()
    # 1) remove vazamento temporal
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])
    # 2) target binário
    df["reward"] = (df["y"].str.lower() == "yes").astype(int)
    # 3) braço registrado no log histórico
    df = df[df["contact"].isin(CHANNELS) & df["day_of_week"].isin(DAYS)]
    df["logged_arm"] = [
        arm_id(c, d) for c, d in zip(df["contact"], df["day_of_week"])
    ]
    # 4) perfil simples do cliente (usado no Golden Set e na API)
    df["age_band"] = pd.cut(
        df["age"], bins=[0, 30, 45, 60, 120],
        labels=["<=30", "31-45", "46-60", "60+"],
    )
    return df.reset_index(drop=True)


def make_offline_sample(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    """Gera uma amostra SINTÉTICA com o mesmo esquema da base Kaggle, apenas
    para smoke-test offline (CI / máquina sem o CSV). Taxas de conversão
    aproximam as ordens de grandeza da base real (~11% global)."""
    rng = np.random.default_rng(seed)
    jobs = ["admin.", "blue-collar", "technician", "services", "management",
            "retired", "student", "self-employed"]
    df = pd.DataFrame({
        "age": rng.integers(18, 90, n),
        "job": rng.choice(jobs, n),
        "marital": rng.choice(["married", "single", "divorced"], n),
        "education": rng.choice(["basic.9y", "high.school", "university.degree",
                                 "professional.course"], n),
        "contact": rng.choice(CHANNELS, n, p=[0.65, 0.35]),
        "day_of_week": rng.choice(DAYS, n),
        "campaign": rng.integers(1, 10, n),
        "pdays": rng.choice([999, 3, 6, 10], n, p=[0.9, 0.04, 0.03, 0.03]),
        "previous": rng.integers(0, 4, n),
        "poutcome": rng.choice(["nonexistent", "failure", "success"], n,
                               p=[0.86, 0.10, 0.04]),
        "duration": rng.integers(30, 1200, n),  # presente para demonstrar o descarte
    })
    base = {"cellular": 0.14, "telephone": 0.06}
    day_boost = {"mon": -0.02, "tue": 0.01, "wed": 0.01, "thu": 0.02, "fri": -0.01}
    p = np.array([
        min(max(base[c] + day_boost[d] + (0.25 if po == "success" else 0.0), 0.01), 0.95)
        for c, d, po in zip(df["contact"], df["day_of_week"], df["poutcome"])
    ])
    df["y"] = np.where(rng.random(n) < p, "yes", "no")
    return df


if __name__ == "__main__":
    if not DATA_PATH.exists() and not SAMPLE_PATH.exists():
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        make_offline_sample().to_csv(SAMPLE_PATH, sep=";", index=False)
        print(f"Amostra offline criada em {SAMPLE_PATH}")
    df = prepare(load_dataset())
    print(f"Fonte: {df.attrs.get('source', 'kaggle')} | linhas: {len(df)}")
    print(df[["age_band", "contact", "day_of_week", "logged_arm", "reward"]].head())
