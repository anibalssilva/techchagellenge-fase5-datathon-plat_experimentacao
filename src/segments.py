"""
NudgeFinance — segmentação do cliente (contexto da decisão).

O bandit não-contextual aprende um único ranking de braços e devolve a mesma
resposta para todo cliente. Aqui o contexto entra na decisão: cada segmento
mantém seu próprio posterior, então perfis distintos recebem abordagens
distintas — que é o que o desafio pede ao permitir "outra variação contextual,
desde que ... mostre como o contexto entra na decisão".

As dimensões vêm de colunas REAIS da base Kaggle, nunca de features fabricadas:

  * `age_band`  — faixa etária. A relação com conversão é fortemente
    não-linear nesta base: os extremos (estudantes e aposentados) respondem
    muito acima da faixa central economicamente ativa.
  * `poutcome`  — resultado da campanha anterior. É o preditor isolado mais
    forte do log: quem já aceitou antes tem propensão muito maior.
  * fadiga      — derivada de `campaign` (nº de contatos nesta campanha).
    Correlação negativa conhecida: insistência degrada resposta.

Cold start hierárquico: segmento com volume abaixo de MIN_SEGMENT_EVENTS não
sustenta posterior próprio e recai no pai (`poutcome` isolado) e, em último
caso, no global. Isso evita que um segmento raro decida com 3 observações.
"""

from __future__ import annotations

import pandas as pd

# Faixas etárias: cortes em 30 e 60 isolam os extremos de alta resposta
# (jovens em formação e aposentados) da faixa central.
AGE_BINS = [0, 30, 45, 60, 120]
AGE_LABELS = ["<=30", "31-45", "46-60", "60+"]

# Fadiga de contato a partir de `campaign`.
FATIGUE_BINS = [0, 2, 5, 10**6]
FATIGUE_LABELS = ["baixa", "media", "alta"]

# Abaixo disso o segmento não sustenta posterior próprio.
MIN_SEGMENT_EVENTS = 150

GLOBAL_SEGMENT = "global"


def age_band(age: int) -> str:
    for limite, rotulo in zip(AGE_BINS[1:], AGE_LABELS):
        if age <= limite:
            return rotulo
    return AGE_LABELS[-1]


def fatigue_level(campaign: int) -> str:
    for limite, rotulo in zip(FATIGUE_BINS[1:], FATIGUE_LABELS):
        if campaign <= limite:
            return rotulo
    return FATIGUE_LABELS[-1]


def segment_key(age: int, poutcome: str, campaign: int = 1) -> str:
    """Chave do segmento mais específico para um cliente."""
    return f"{age_band(age)}|{poutcome}|{fatigue_level(campaign)}"


def parent_keys(key: str) -> list[str]:
    """Cadeia de fallback, do mais específico ao global."""
    partes = key.split("|")
    if len(partes) != 3:
        return [GLOBAL_SEGMENT]
    _, poutcome, _ = partes
    return [poutcome, GLOBAL_SEGMENT]


def resolve_segment(key: str, disponiveis: set[str] | dict) -> str:
    """Devolve o segmento treinado a usar, subindo a hierarquia se preciso."""
    if key in disponiveis:
        return key
    for pai in parent_keys(key):
        if pai in disponiveis:
            return pai
    return GLOBAL_SEGMENT


def assign_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Anexa `segment` (específico) e `segment_effective` (após colapso por
    volume) ao dataframe preparado."""
    df = df.copy()
    df["age_band_seg"] = [age_band(a) for a in df["age"]]
    df["fatigue"] = [fatigue_level(c) for c in df["campaign"]]
    df["segment"] = [
        f"{a}|{p}|{f}"
        for a, p, f in zip(df["age_band_seg"], df["poutcome"], df["fatigue"])
    ]

    # Segmentos com volume suficiente mantêm posterior próprio; os demais
    # colapsam no pai, para que nenhuma decisão se apoie em ruído.
    volume = df["segment"].value_counts()
    densos = set(volume[volume >= MIN_SEGMENT_EVENTS].index)

    df["segment_effective"] = [
        s if s in densos else parent_keys(s)[0] for s in df["segment"]
    ]
    return df


def segment_catalog(df: pd.DataFrame) -> list[str]:
    """Segmentos efetivamente treinados, em ordem estável."""
    return sorted(df["segment_effective"].unique())


def describe_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Volume e conversão por segmento efetivo — usado na auditoria e na
    interface para justificar a granularidade escolhida."""
    g = (
        df.groupby("segment_effective", observed=True)
        .agg(eventos=("reward", "size"), conversao=("reward", "mean"))
        .sort_values("eventos", ascending=False)
    )
    g["conversao"] = g["conversao"].round(4)
    return g.reset_index().rename(columns={"segment_effective": "segmento"})
