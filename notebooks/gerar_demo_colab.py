"""
Gera notebooks/demo_colab.ipynb.

O notebook é escrito por script, e não editado à mão, para que o JSON fique
sempre válido e para que o conteúdo possa ser revisado como código no diff.
Rode `python notebooks/gerar_demo_colab.py` após alterar a demo.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "https://github.com/anibalssilva/techchagellenge-fase5-datathon-plat_experimentacao.git"
API = "https://nudgefinance-api.onrender.com"
APP = "https://nudgefinance-app.onrender.com"


def md(*linhas: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _src(linhas)}


def code(*linhas: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _src(linhas)}


def _src(linhas) -> list[str]:
    texto = "\n".join(linhas)
    partes = texto.split("\n")
    return [p + "\n" for p in partes[:-1]] + [partes[-1]]


CELULAS = [
    md(
        "# 🎯 NudgeFinance — Plataforma de Experimentação Adaptativa",
        "",
        "**Datathon 7MLET · Pós Tech FIAP · Fase 5**",
        "",
        "Multi-Armed Bandit que decide **como e quando** abordar cada cliente de uma",
        "instituição financeira — canal × dia da semana —, aprendendo com as respostas",
        "observadas em vez de seguir regra fixa.",
        "",
        "> **Posicionamento responsável:** apoio à decisão de *comunicação*. Não recomenda",
        "> comprar, vender ou manter produtos financeiros.",
        "",
        "| | |",
        "|---|---|",
        f"| Plataforma no ar | {APP} |",
        f"| API no ar | {API}/docs |",
        f"| Repositório | {REPO.replace('.git', '')} |",
        "",
        "**Rode as células em ordem** (`Ctrl+F9` roda tudo). Leva cerca de 2 minutos.",
    ),

    md("## Etapa 0 — Preparação do ambiente"),
    code(
        "# Clona o repositório e instala as dependências. Nada precisa ser configurado.",
        "!git clone -q " + REPO + " nudgefinance 2>/dev/null || echo 'já clonado'",
        "%cd nudgefinance",
        "!pip install -q -e . 2>&1 | tail -1",
        "",
        "import warnings; warnings.filterwarnings('ignore')",
        "import numpy as np, pandas as pd",
        "import matplotlib.pyplot as plt",
        "print('ambiente pronto')",
    ),

    md(
        "## Etapa 1 — Base Kaggle e EDA",
        "",
        "[Bank Marketing — henriqueyamahata](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing)",
        " · CC BY 4.0 · origem: UCI ML Repository (Moro et al., 2014)",
        "",
        "A coluna **`duration` é descartada**: ela só é conhecida *depois* da ligação, então",
        "usá-la como feature seria vazamento temporal e invalidaria a avaliação.",
    ),
    code(
        "from src.prepare_data import load_dataset, prepare, ARM_NAMES",
        "",
        "df_raw = load_dataset()",
        "print(f'fonte: {df_raw.attrs[\"source\"]} | registros: {len(df_raw):,}'.replace(',', '.'))",
        "print(f'colunas: {len(df_raw.columns)}')",
        "df_raw.head(3)",
    ),
    code(
        "df = prepare(df_raw)",
        "print(f'após preparação: {len(df):,} eventos'.replace(',', '.'))",
        "print(f'conversão global: {df.reward.mean():.2%}')",
        "print(f'\\nbraços ({len(ARM_NAMES)}): ' + ', '.join(ARM_NAMES[:3]) + ' ...')",
        "",
        "# Conversão por canal e por dia — a motivação para os braços serem canal × dia.",
        "fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))",
        "df.groupby('contact').reward.mean().plot.bar(ax=ax[0], color='#2a78d6', rot=0)",
        "ax[0].set_title('conversão por canal'); ax[0].set_ylabel('')",
        "df.groupby('day_of_week').reward.mean().reindex(['mon','tue','wed','thu','fri']).plot.bar(",
        "    ax=ax[1], color='#eb6834', rot=0)",
        "ax[1].set_title('conversão por dia'); ax[1].set_ylabel('')",
        "for a in ax: a.spines[['top','right']].set_visible(False)",
        "plt.tight_layout(); plt.show()",
    ),

    md(
        "## Etapa 2 — Formulação e contexto",
        "",
        "| Elemento | Definição |",
        "|---|---|",
        "| **Braços (10)** | canal (`cellular`, `telephone`) × dia (`mon`–`fri`) |",
        "| **Recompensa** | `y` (assinou depósito) → {1, 0} |",
        "| **Contexto** | segmento = faixa etária × `poutcome` × fadiga |",
        "| **Avaliação** | *offline replay* (Li et al., 2011) |",
        "",
        "O contexto entra na decisão de duas formas, e o projeto implementa as duas:",
        "",
        "- **Segmentada** — um posterior Beta por célula. Interpretável, auditável caso a caso.",
        "- **Contextual** — regressão por braço sobre **30 features** com *todas* as variáveis",
        "  (idade, profissão, estado civil, escolaridade, histórico). Sem célula, então",
        "  combinações nunca vistas são cobertas por generalização.",
    ),
    code(
        "from src.segments import assign_segments, describe_segments",
        "from src.features import DIM, feature_names",
        "",
        "df = assign_segments(df)",
        "perfil = describe_segments(df)",
        "print(f'segmentos com posterior próprio: {len(perfil)}')",
        "print(f'dimensão do vetor de contexto: {DIM} features')",
        "print(f'exemplos: {feature_names()[1:5]}')",
        "perfil.head(8)",
    ),

    md(
        "## Etapa 3 — Baseline vs. políticas adaptativas",
        "",
        "**Baseline: a regra fixa legada** — abordar todo mundo por `telephone|mon`. É o",
        "contrafactual honesto do que a instituição fazia antes da personalização.",
        "",
        "> Um baseline guloso sobre a média empírica seria adversário artificialmente duro:",
        "> em ambiente estacionário, explotação pura é ótima e a exploração aparece só como",
        "> custo. Isso mediria o preço da exploração, não o ganho da personalização.",
    ),
    code(
        "# O repositório já traz models/policies.json treinado sobre a base real.",
        "# Para retreinar do zero (leva ~80 s), troque para True.",
        "RETREINAR = False",
        "",
        "if RETREINAR:",
        "    from src.train import run",
        "    bundle = run()",
        "else:",
        "    from src.decision import load_policies",
        "    bundle = load_policies()",
        "    print('política carregada do artefato versionado no repositório')",
        "",
        "print(f\"\\ntreinada sobre {bundle['params']['n_events']:,} eventos reais\".replace(',', '.'))",
    ),
    code(
        "mf = bundle['metrics_full']",
        "PT = {'thompson_sampling':'Thompson (segmentado)', 'thompson_contextual':'Thompson contextual',",
        "      'linucb':'LinUCB (contextual)', 'epsilon_greedy':'Epsilon-Greedy',",
        "      'ucb1':'UCB1', 'baseline':'Baseline (regra fixa)'}",
        "",
        "tab = (pd.DataFrame([{'política': PT.get(k, k), 'conversão': v['conversion_rate'],",
        "                      'desvio': v['conversion_rate_std'], 'eventos': v['matched_events']}",
        "                     for k, v in mf.items()])",
        "       .sort_values('conversão', ascending=False).reset_index(drop=True))",
        "base = mf['baseline']['conversion_rate']",
        "tab['vs. regra fixa'] = ((tab['conversão'] - base) / base).map(lambda v: f'{v:+.1%}' if v else '—')",
        "tab.style.format({'conversão': '{:.2%}', 'desvio': '{:.4f}'})",
    ),
    code(
        "fig, ax = plt.subplots(figsize=(9, 3.6))",
        "cores = ['#2a78d6' if p != 'Baseline (regra fixa)' else '#898781' for p in tab['política']]",
        "ax.bar(tab['política'], tab['conversão'], color=cores, width=.62)",
        "ax.errorbar(tab['política'], tab['conversão'], yerr=tab['desvio'],",
        "            fmt='none', ecolor='#52514e', capsize=4, lw=1.2)",
        "for i, (c, d) in enumerate(zip(tab['conversão'], tab['desvio'])):",
        "    ax.text(i, c + d + .004, f'{c:.2%}', ha='center', fontsize=9, color='#52514e')",
        "ax.set_ylabel('conversão média'); ax.set_ylim(0, tab['conversão'].max() * 1.22)",
        "ax.set_title('Offline replay sobre a base real · 5 seeds · barras = desvio entre seeds',",
        "             fontsize=10, color='#52514e', loc='left')",
        "ax.spines[['top','right']].set_visible(False)",
        "plt.xticks(rotation=18, ha='right'); plt.tight_layout(); plt.show()",
        "",
        "print(f\"Uplift Thompson vs. regra fixa: {bundle['uplift_ts_vs_baseline_rel']:+.1%} relativo\")",
    ),

    md(
        "### Um achado que vale registrar",
        "",
        "Segmentar, no primeiro corte, **piorou** o modelo: 0,1475 → 0,1163. A causa é",
        "diluição — 24 segmentos × 10 braços = 240 células para ~4.100 eventos casados.",
        "",
        "A correção foi **shrinkage hierárquico**: o prior de cada segmento passa a ser o",
        "posterior global (κ = 40 pseudo-observações). Segmento raso decide como o global;",
        "só quem tem evidência própria se afasta. Resultado: **0,1524** — acima do modelo",
        "sem segmentação.",
    ),

    md(
        "## Etapa 4 — Golden Set (5 casos)",
        "",
        "Os mesmos cinco casos rodam como teste executável em `tests/test_golden_set.py`,",
        "de modo que uma regressão de modelo quebra o CI em vez de passar despercebida.",
    ),
    code(
        "from src.decision import recommend, compare, FATIGUE_SUPPRESS_THRESHOLD",
        "",
        "GOLDEN = [",
        "    ('1 · Jovem digital',        dict(age=26, job='student',    marital='single',   education='university.degree', poutcome='nonexistent', campaign=1)),",
        "    ('2 · Sucesso anterior',     dict(age=34, job='technician', marital='married',  education='professional.course', poutcome='success', campaign=2)),",
        "    ('3 · Aposentado',           dict(age=71, job='retired',    marital='married',  education='basic.4y', poutcome='nonexistent', campaign=2)),",
        "    ('4 · Cliente fatigado',     dict(age=45, job='blue-collar',marital='divorced', education='high.school', poutcome='failure', campaign=9)),",
        "    ('5 · Gestora sênior',       dict(age=52, job='management', marital='married',  education='university.degree', poutcome='success', campaign=3)),",
        "]",
        "",
        "linhas = []",
        "for nome, perfil in GOLDEN:",
        "    r = recommend(bundle, **perfil)",
        "    linhas.append({",
        "        'caso': nome,",
        "        'segmento': r['segment_effective'],",
        "        'decisão': r['recommended_arm'] or '— SUPRIMIR CONTATO —',",
        "        'conv. estimada': r['estimated_conversion'],",
        "        'justificativa': r['reason_codes'][-1][:68],",
        "    })",
        "pd.DataFrame(linhas).style.format({'conv. estimada': lambda v: '—' if pd.isna(v) else f'{v:.1%}'})",
    ),

    md(
        "## O contexto age — e as duas famílias agem de forma diferente",
        "",
        "Este é o ponto que separa personalização real de promessa: trocando **apenas a",
        "profissão**, mantendo idade e histórico, as políticas contextuais reagem e as",
        "segmentadas não. Ambos os comportamentos são intencionais e têm teste que os fixa.",
    ),
    code(
        "comparacao = []",
        "for job in ['student', 'blue-collar', 'retired', 'management']:",
        "    linha = {'profissão': job}",
        "    for pol in ['linucb', 'thompson_contextual', 'thompson_sampling']:",
        "        r = recommend(bundle, age=30, job=job, marital='single',",
        "                      education='high.school', poutcome='nonexistent',",
        "                      campaign=1, policy=pol)",
        "        linha[PT.get(pol, pol)] = f\"{r['recommended_arm']}  ({r['estimated_conversion']:.1%})\"",
        "    comparacao.append(linha)",
        "",
        "print('Mesma idade (30), mesmo histórico — só a profissão muda:\\n')",
        "pd.DataFrame(comparacao)",
    ),

    md(
        "## O guardrail de fadiga",
        "",
        "O limiar **não é arbitrado**: na base, a conversão cai monotonicamente com o número",
        "de contatos, e no **8º** passa a ser inferior a metade da taxa global.",
        "",
        "E o guardrail **suprime o contato**, em vez de trocar de canal. Trocar seria inócuo:",
        "o celular domina o ranking em todos os segmentos, então mascarar o telefone nunca",
        "mudaria a escolha — o reason code apareceria sem que nada mudasse.",
    ),
    code(
        "g = df.groupby('campaign').agg(eventos=('reward','size'), conversao=('reward','mean'))",
        "g = g[g.eventos >= 100]",
        "",
        "fig, ax = plt.subplots(figsize=(8, 3))",
        "ax.plot(g.index, g.conversao, 'o-', color='#2a78d6', lw=2, ms=5)",
        "ax.axhline(df.reward.mean()/2, ls='--', color='#9a4b06', lw=1.2,",
        "           label='metade da taxa global')",
        "ax.axvline(FATIGUE_SUPPRESS_THRESHOLD, ls=':', color='#9b2c2c', lw=1.5,",
        "           label=f'limiar do guardrail ({FATIGUE_SUPPRESS_THRESHOLD})')",
        "ax.set_xlabel('contatos nesta campanha'); ax.set_ylabel('conversão')",
        "ax.legend(frameon=False, fontsize=9); ax.spines[['top','right']].set_visible(False)",
        "plt.tight_layout(); plt.show()",
        "",
        "for c in [7, 8, 9]:",
        "    r = recommend(bundle, age=45, poutcome='failure', campaign=c)",
        "    print(f'  {c} contatos -> {r[\"action\"]:<9} {r[\"recommended_arm\"] or \"(nao contatar)\"}')",
    ),

    md(
        "## Etapa 5 — O serviço no ar",
        "",
        "A mesma decisão que este notebook produz é servida por uma API pública. O núcleo",
        "de decisão (`src/decision.py`) é compartilhado, então não há duas implementações",
        "para divergir.",
    ),
    code(
        "import requests, json",
        "",
        "cliente = {'age': 26, 'job': 'student', 'marital': 'single',",
        "           'education': 'university.degree', 'poutcome': 'nonexistent', 'campaign': 1}",
        "",
        "print('Primeira chamada pode levar ~50 s: a instância gratuita hiberna.\\n')",
        f"r = requests.post('{API}/compare', json=cliente, timeout=120).json()",
        "",
        "print('O que cada política decidiria para o mesmo cliente:\\n')",
        "for k, v in r.items():",
        "    if k == '_meta':",
        "        continue",
        "    conv = f\"{v['estimated_conversion']:.1%}\" if v['estimated_conversion'] else '—'",
        "    print(f\"  {PT.get(k, k):<26} {str(v['recommended_arm']):<16} {conv}\")",
        "print(f\"\\n  {r['_meta']}\")",
    ),
    code(
        "# Reason codes: toda decisão explica qual segmento e qual posterior a produziu.",
        f"r = requests.post('{API}/recommend',",
        "                  json={**cliente, 'policy': 'linucb'}, timeout=120).json()",
        "for rc in r['reason_codes']:",
        "    print(' •', rc)",
        "print('\\n', r['disclaimer'])",
    ),

    md(
        "## Etapa 7 — Rastreabilidade (MLflow)",
        "",
        "Cada execução de `src/train.py` registra parâmetros, métricas de todas as políticas",
        "e o `policies.json` como artefato.",
    ),
    code(
        "# Só existe se o treino tiver rodado neste ambiente (RETREINAR = True).",
        "import os",
        "if os.path.exists('mlflow.db'):",
        "    import mlflow",
        "    mlflow.set_tracking_uri('sqlite:///mlflow.db')",
        "    runs = mlflow.search_runs(experiment_names=['nudgefinance-datathon'])",
        "    cols = [c for c in runs.columns if c.startswith(('metrics.thompson', 'metrics.baseline', 'metrics.uplift'))]",
        "    display(runs[cols].head())",
        "else:",
        "    print('Rode com RETREINAR = True para gerar o tracking, ou veja localmente:')",
        "    print('  mlflow ui --backend-store-uri sqlite:///mlflow.db')",
        "    print('\\nParâmetros registrados a cada run:')",
        "    for k, v in bundle['params'].items():",
        "        print(f'  {k:<24} {v}')",
    ),

    md(
        "## Limitações — o que este número não é",
        "",
        "- **O log é observacional, não randomizado.** Os braços aparecem com frequências",
        "  desiguais (`cellular` ~11–14% cada, `telephone` ~7%). O replay pressupõe log",
        "  aleatório, então o efeito do braço está parcialmente confundido com o perfil de",
        "  quem o recebeu. O uplift é estimativa **offline**; confirmação exigiria teste",
        "  online com alocação aleatória.",
        "- **A avaliação offline penaliza exploração por construção** — explorar significa",
        "  escolher braços que não coincidem com o log. O argumento a favor do bandit não é",
        "  o ponto percentual num log congelado, é não congelar a decisão.",
        "- **Sem sinais comportamentais de aplicativo.** A visão de produto (inferir",
        "  ansiedade, aversão à perda) exige telemetria que esta base não contém. A",
        "  segmentação atual é um proxy honesto sobre colunas reais.",
        "- **Fronteira ética.** A recompensa aqui é engajamento com a comunicação, nunca",
        "  conversão em produto sob estado emocional inferido.",
        "",
        "---",
        "",
        f"**Plataforma interativa:** {APP}  ",
        f"**API:** {API}/docs  ",
        f"**Código:** {REPO.replace('.git', '')}",
    ),
]


def main() -> None:
    nb = {
        "cells": CELULAS,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    destino = Path(__file__).resolve().parent / "demo_colab.ipynb"
    destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{destino} — {len(CELULAS)} células")


if __name__ == "__main__":
    main()
