"""
NudgeFinance — codificação de contexto para os bandits contextuais.

Transforma a linha do cliente num vetor de features. É o que permite usar
TODAS as variáveis do log sem fragmentar os dados: um bandit segmentado precisa
de uma célula por combinação (4 faixas × 12 profissões × 4 estados civis × 8
escolaridades × 3 poutcome × 3 níveis de fadiga = 13.824 células para ~4.100
eventos casados), enquanto o contextual aprende um vetor de pesos por braço e
generaliza para combinações nunca observadas.

Codificação: one-hot com categoria de referência descartada (evita
multicolinearidade com o intercepto) para as categóricas, e as numéricas
padronizadas. `duration` continua fora — vazamento temporal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Categorias observadas na base Kaggle. Fixadas em código para que treino e
# serving produzam exatamente o mesmo vetor — desalinhamento aqui é a origem
# clássica de deriva entre offline e online.
AGE_BANDS = ["<=30", "31-45", "46-60", "60+"]
JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown"]
MARITALS = ["divorced", "married", "single", "unknown"]
EDUCATIONS = ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
              "professional.course", "university.degree", "unknown"]
POUTCOMES = ["failure", "nonexistent", "success"]

# Categoria de referência por variável (absorvida pelo intercepto).
REFERENCIAS = {
    "age_band": "31-45",        # faixa mais numerosa
    "job": "admin.",            # profissão mais numerosa
    "marital": "married",
    "education": "university.degree",
    "poutcome": "nonexistent",  # ausência de campanha anterior
}

# Numéricas: (nome, media, desvio) — padronização com constantes fixas, para
# que o serving não dependa de recalcular estatísticas do lote.
NUMERICAS = {
    "campaign_log": (0.75, 0.55),   # log1p(campaign)
    "previous": (0.17, 0.49),
    "pdays_contatado": (0.04, 0.19),  # indicador: já foi contatado antes
}


def _onehot(valor: str, categorias: list[str], referencia: str) -> list[float]:
    return [1.0 if valor == c else 0.0 for c in categorias if c != referencia]


def feature_names() -> list[str]:
    nomes = ["intercept"]
    for var, cats in [("age_band", AGE_BANDS), ("job", JOBS), ("marital", MARITALS),
                      ("education", EDUCATIONS), ("poutcome", POUTCOMES)]:
        ref = REFERENCIAS[var]
        nomes += [f"{var}={c}" for c in cats if c != ref]
    nomes += list(NUMERICAS)
    return nomes


DIM = len(feature_names())


def encode(*, age: int, job: str = "unknown", marital: str = "unknown",
           education: str = "unknown", poutcome: str = "nonexistent",
           campaign: int = 1, previous: int = 0, pdays: int = 999) -> np.ndarray:
    """Vetor de contexto de um cliente. Categorias desconhecidas caem em
    'unknown' quando existe, ou viram a referência (todas as dummies em zero)."""
    from src.segments import age_band

    def _norm(v: str, cats: list[str]) -> str:
        if v in cats:
            return v
        return "unknown" if "unknown" in cats else cats[0]

    x = [1.0]
    x += _onehot(age_band(age), AGE_BANDS, REFERENCIAS["age_band"])
    x += _onehot(_norm(job, JOBS), JOBS, REFERENCIAS["job"])
    x += _onehot(_norm(marital, MARITALS), MARITALS, REFERENCIAS["marital"])
    x += _onehot(_norm(education, EDUCATIONS), EDUCATIONS, REFERENCIAS["education"])
    x += _onehot(_norm(poutcome, POUTCOMES), POUTCOMES, REFERENCIAS["poutcome"])

    brutos = {
        "campaign_log": float(np.log1p(max(campaign, 0))),
        "previous": float(previous),
        # pdays=999 significa "nunca contatado" — vira indicador binário, porque
        # tratar 999 como número deformaria qualquer escala.
        "pdays_contatado": 0.0 if pdays == 999 else 1.0,
    }
    for nome, (mu, sd) in NUMERICAS.items():
        x.append((brutos[nome] - mu) / sd)

    return np.asarray(x, dtype=float)


def encode_frame(df: pd.DataFrame) -> np.ndarray:
    """Matriz de contexto (n × DIM) para um dataframe já preparado."""
    return np.vstack([
        encode(age=r.age, job=r.job, marital=r.marital, education=r.education,
               poutcome=r.poutcome, campaign=r.campaign,
               previous=getattr(r, "previous", 0), pdays=getattr(r, "pdays", 999))
        for r in df.itertuples(index=False)
    ])
