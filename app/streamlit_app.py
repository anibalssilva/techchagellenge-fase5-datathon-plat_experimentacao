"""
NudgeFinance — plataforma de experimentação adaptativa.

Interface sobre as políticas treinadas em src/train.py. Permite submeter um
perfil de cliente e ver, lado a lado, o que cada política decidiria — tornando
observável o trade-off entre exploração e explotação que costuma ficar
abstrato numa tabela de métricas.

A decisão vem de src/decision.py, o mesmo núcleo que a API serve: o que se
testa aqui é exatamente o que o endpoint responde.

Execução:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision import (FATIGUE_SUPPRESS_THRESHOLD, PolicyUnavailable,
                          available_policies, compare, load_policies, recommend)

# Paleta validada contra a superfície clara (banda de luminosidade, piso de
# croma, separação para daltonismo e contraste).
AZUL, LARANJA = "#2a78d6", "#eb6834"
TINTA_SEC, GRADE = "#52514e", "#e1e0d9"

DIA_PT = {"mon": "segunda", "tue": "terça", "wed": "quarta",
          "thu": "quinta", "fri": "sexta"}
CANAL_PT = {"cellular": "celular", "telephone": "telefone fixo"}
POL_PT = {"thompson_sampling": "Thompson Sampling (segmentado)",
          "epsilon_greedy": "Epsilon-Greedy", "ucb1": "UCB1",
          "linucb": "LinUCB (contextual)",
          "thompson_contextual": "Thompson contextual",
          "baseline": "Baseline (regra fixa)"}
FAMILIA = {"thompson_sampling": "segmentada", "epsilon_greedy": "global",
           "ucb1": "global", "linucb": "contextual",
           "thompson_contextual": "contextual", "baseline": "regra fixa"}

# Golden Set — 5 casos, como pede a Etapa 4.
GOLDEN = {
    "1 · Jovem digital": dict(age=26, job="student", marital="single",
                              education="university.degree",
                              poutcome="nonexistent", campaign=1),
    "2 · Profissional com sucesso anterior": dict(age=34, job="technician",
                                                  marital="married",
                                                  education="professional.course",
                                                  poutcome="success", campaign=2),
    "3 · Aposentado": dict(age=71, job="retired", marital="married",
                           education="basic.4y", poutcome="nonexistent", campaign=2),
    "4 · Cliente fatigado": dict(age=45, job="blue-collar", marital="divorced",
                                 education="high.school", poutcome="failure",
                                 campaign=9),
    "5 · Gestora sênior": dict(age=52, job="management", marital="married",
                               education="university.degree", poutcome="success",
                               campaign=3),
}
POUTCOMES = ["nonexistent", "failure", "success"]
JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown"]
MARITALS = ["divorced", "married", "single", "unknown"]
EDUCATIONS = ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
              "professional.course", "university.degree", "unknown"]

st.set_page_config(page_title="NudgeFinance — Experimentação Adaptativa",
                   page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False)
def _bundle() -> dict:
    return load_policies()


try:
    B = _bundle()
except PolicyUnavailable as exc:
    st.error(f"{exc}\n\nRode `python -m src.train` para gerar `models/policies.json`.")
    st.stop()

st.title("🎯 NudgeFinance")
st.caption(
    "Plataforma de experimentação adaptativa — Multi-Armed Bandit decide **como e quando** "
    "abordar cada cliente (canal × dia da semana), com uma política por segmento. "
    "Apoio à decisão de *comunicação*: não recomenda comprar, vender ou manter produtos."
)

t_dec, t_pol, t_perf = st.tabs(
    ["Decisão e comparação", "Política aprendida", "Desempenho"]
)

# ─────────────────────── Decisão e comparação ───────────────────────
with t_dec:
    col_in, col_out = st.columns([1, 1.6], gap="large")

    with col_in:
        st.subheader("Perfil do cliente")
        caso = st.selectbox("Golden Set", ["— personalizado —", *GOLDEN],
                            help="Os 5 casos de teste exigidos na Etapa 4.")
        base = GOLDEN.get(caso, dict(age=34, job="admin.", marital="married",
                                     education="university.degree",
                                     poutcome="nonexistent", campaign=1))

        age = st.slider("Idade", 18, 100, base["age"])
        job = st.selectbox("Profissão", JOBS, index=JOBS.index(base["job"]))
        marital = st.selectbox("Estado civil", MARITALS,
                               index=MARITALS.index(base["marital"]))
        education = st.selectbox("Escolaridade", EDUCATIONS,
                                 index=EDUCATIONS.index(base["education"]))
        poutcome = st.selectbox("Resultado da campanha anterior", POUTCOMES,
                                index=POUTCOMES.index(base["poutcome"]))
        campaign = st.number_input(
            "Contatos nesta campanha", 1, 50, base["campaign"],
            help=f"A partir de {FATIGUE_SUPPRESS_THRESHOLD} o guardrail suprime o contato.",
        )

        st.divider()
        st.caption(
            "**Políticas segmentadas** usam idade, resultado anterior e fadiga — as três "
            "que definem a célula. **Políticas contextuais** usam também profissão, "
            "estado civil e escolaridade, como vetor de features. Trocar a profissão "
            "move as contextuais e não move as segmentadas: é a diferença entre os dois "
            "desenhos, visível na tabela ao lado."
        )

    with col_out:
        st.subheader("O que cada política decidiria")

        cmp = compare(B, age=int(age), job=job, marital=marital,
                      education=education, poutcome=poutcome,
                      campaign=int(campaign))
        meta = cmp.pop("_meta")

        principal = cmp["thompson_sampling"]
        st.markdown(
            f"<div style='color:{TINTA_SEC};font-size:.82rem;'>segmento</div>"
            f"<div style='font-family:ui-monospace,monospace;font-size:1rem;"
            f"margin-bottom:14px;'>{principal['segment_effective']}</div>",
            unsafe_allow_html=True,
        )

        linhas = []
        for nome, r in cmp.items():
            if r["action"] == "suppress":
                decisao, conv = "— suprimir contato —", None
            else:
                decisao = (f"{CANAL_PT.get(r['channel'], r['channel'])} · "
                           f"{DIA_PT.get(r['day_of_week'], r['day_of_week'])}")
                conv = r["estimated_conversion"]
            linhas.append({
                "política": POL_PT.get(nome, nome),
                "família": FAMILIA.get(nome, "—"),
                "decisão": decisao,
                "braço": r["recommended_arm"] or "—",
                "conversão estimada": conv,
            })
        st.dataframe(
            pd.DataFrame(linhas).style.format(
                {"conversão estimada": lambda v: "—" if pd.isna(v) else f"{v:.2%}"}
            ),
            use_container_width=True, hide_index=True,
        )

        if meta["policies_diverge"]:
            st.info(
                f"**As políticas divergem neste perfil** — {meta['distinct_arms']} braços "
                "distintos. É exatamente o trade-off exploração × explotação: cada "
                "algoritmo pondera de forma diferente a evidência acumulada."
            )
        else:
            st.success(
                "Todas as políticas convergiram para o mesmo braço — sinal de que a "
                "evidência neste segmento é forte o bastante para não haver dúvida."
            )

        if principal["guardrail_triggered"]:
            st.warning(
                f"⚠️ **Guardrail de fadiga acionado.** Com {campaign} contatos, a conversão "
                "esperada cai abaixo de metade da taxa global — o sistema recomenda "
                "**não contatar**, em vez de insistir por outro canal."
            )

        st.markdown("**Reason codes — Thompson Sampling**")
        for rc in principal["reason_codes"]:
            st.markdown(f"- `{rc}`")
        st.caption(principal["disclaimer"])

        with st.expander("Resposta JSON (idêntica à do endpoint `POST /compare`)"):
            st.json(cmp)

# ─────────────────────── Política aprendida ───────────────────────
with t_pol:
    st.subheader("Posterior por braço")
    c1, c2 = st.columns([1, 1])
    # Apenas as políticas segmentadas: as contextuais não mantêm posterior por
    # célula — o que elas aprendem é um vetor de pesos, exposto mais abaixo.
    pol = c1.selectbox("Política", list(B["policies"]),
                       format_func=lambda p: POL_PT.get(p, p))
    seg = c2.selectbox("Segmento", B["segments"])

    snap = B["policies"][pol]["segments"][seg]
    arms = pd.DataFrame({
        "braço": snap["arm_names"],
        "conversão": snap["estimated_means"],
        "seleções": snap["counts"],
    })
    arms["canal"] = arms["braço"].str.split("|").str[0].map(CANAL_PT)
    arms["rótulo"] = arms["conversão"].map(lambda v: f"{v:.1%}")
    arms = arms.sort_values("conversão", ascending=False)
    ordem = arms["braço"].tolist()
    limite = float(arms["conversão"].max()) * 1.18 or 1.0

    eixo = alt.Chart(arms).encode(
        y=alt.Y("braço:N", sort=ordem, title=None,
                axis=alt.Axis(labelColor=TINTA_SEC, domainColor=GRADE,
                              ticks=False, labelOverlap=False)),
    )
    barras = eixo.mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("conversão:Q", title="conversão estimada",
                scale=alt.Scale(domain=[0, limite], nice=False),
                axis=alt.Axis(format="%", grid=True, gridColor=GRADE,
                              labelColor=TINTA_SEC, domain=False, tickCount=5)),
        color=alt.Color("canal:N",
                        scale=alt.Scale(domain=list(CANAL_PT.values()),
                                        range=[AZUL, LARANJA]),
                        legend=alt.Legend(title="canal", orient="top",
                                          labelColor=TINTA_SEC, titleColor=TINTA_SEC)),
        tooltip=[alt.Tooltip("braço:N"), alt.Tooltip("conversão:Q", format=".2%"),
                 alt.Tooltip("seleções:Q")],
    )
    rotulos = eixo.mark_text(align="left", dx=6, color=TINTA_SEC).encode(
        x="conversão:Q", text="rótulo:N")
    st.altair_chart((barras + rotulos).properties(height=36 * len(arms))
                    .configure_view(strokeWidth=0), use_container_width=True)

    st.caption(
        f"Prior hierárquico: o posterior deste segmento parte do posterior **global**, "
        f"não de Beta(1,1). Segmentos rasos decidem como a política global; só os que "
        f"acumulam evidência própria se afastam dela."
    )

    st.markdown("**Volume por segmento**")
    st.dataframe(pd.DataFrame(B["segment_profile"]).head(30)
                 .style.format({"conversao": "{:.2%}"}),
                 use_container_width=True, hide_index=True)

    # ── Pesos das políticas contextuais ──
    if B.get("contextual_policies"):
        st.divider()
        st.subheader("Pesos das políticas contextuais")
        st.caption(
            "As contextuais não têm célula por segmento: aprendem um vetor de pesos "
            "por braço sobre **todas** as variáveis do cliente. É o que permite usar "
            "profissão, estado civil e escolaridade sem fragmentar o log — cruzar tudo "
            "daria 13.824 células para ~4.100 eventos casados."
        )
        cc1, cc2 = st.columns([1, 1])
        pc = cc1.selectbox("Política contextual", list(B["contextual_policies"]),
                           format_func=lambda p: POL_PT.get(p, p))
        snap_c = B["contextual_policies"][pc]
        braco = cc2.selectbox("Braço", snap_c["arm_names"])

        theta = pd.DataFrame({
            "feature": B["feature_names"],
            "peso": snap_c["theta"][snap_c["arm_names"].index(braco)],
        })
        theta = theta[theta.feature != "intercept"]
        theta["abs"] = theta["peso"].abs()
        top = theta.nlargest(12, "abs").sort_values("peso")

        st.altair_chart(
            alt.Chart(top).mark_bar(cornerRadiusEnd=3, height=15).encode(
                x=alt.X("peso:Q", title="peso no modelo linear",
                        axis=alt.Axis(grid=True, gridColor=GRADE,
                                      labelColor=TINTA_SEC, domain=False)),
                y=alt.Y("feature:N", sort=top["feature"].tolist(), title=None,
                        axis=alt.Axis(labelColor=TINTA_SEC, domainColor=GRADE,
                                      ticks=False, labelOverlap=False)),
                color=alt.condition(alt.datum.peso > 0, alt.value(AZUL),
                                    alt.value(LARANJA)),
                tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("peso:Q", format=".4f")],
            ).properties(height=32 * len(top)).configure_view(strokeWidth=0),
            use_container_width=True,
        )
        st.caption(
            "Peso positivo (azul) eleva a conversão estimada daquele braço para "
            "clientes com a característica; negativo (laranja) reduz. Os pesos são "
            "relativos à categoria de referência de cada variável."
        )

# ─────────────────────── Desempenho ───────────────────────
with t_perf:
    st.subheader("Baseline vs. políticas adaptativas")
    st.caption(
        "Conversão média por offline replay (Li et al., 2011) sobre o log real da base "
        "Kaggle, em 5 seeds. A política só observa a recompensa quando escolhe o braço "
        "registrado no log."
    )

    mf = B["metrics_full"]
    perf = pd.DataFrame([
        {"política": POL_PT.get(k, k), "conversão": v["conversion_rate"],
         "desvio": v["conversion_rate_std"], "eventos": v["matched_events"]}
        for k, v in mf.items()
    ]).sort_values("conversão", ascending=False)
    perf["lo"] = perf["conversão"] - perf["desvio"]
    perf["hi"] = perf["conversão"] + perf["desvio"]
    perf["rótulo"] = perf["conversão"].map(lambda v: f"{v:.2%}")

    base_eixo = alt.Chart(perf).encode(
        x=alt.X("política:N", sort="-y", title=None,
                axis=alt.Axis(labelAngle=0, labelColor=TINTA_SEC,
                              domainColor=GRADE, ticks=False)))
    col = base_eixo.mark_bar(cornerRadiusEnd=4, size=54, color=AZUL).encode(
        y=alt.Y("conversão:Q", title="conversão média",
                axis=alt.Axis(format="%", grid=True, gridColor=GRADE,
                              labelColor=TINTA_SEC, domain=False, tickCount=5)),
        tooltip=[alt.Tooltip("política:N"), alt.Tooltip("conversão:Q", format=".2%"),
                 alt.Tooltip("desvio:Q", format=".2%"), alt.Tooltip("eventos:Q")])
    # Barra de erro: desvio entre seeds — o replay é estocástico.
    erro = base_eixo.mark_rule(strokeWidth=1.5, color=TINTA_SEC).encode(
        y="lo:Q", y2="hi:Q")
    txt = base_eixo.mark_text(dy=-10, color=TINTA_SEC).encode(
        y="hi:Q", text="rótulo:N")
    st.altair_chart((col + erro + txt).properties(height=320)
                    .configure_view(strokeWidth=0), use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Uplift Thompson vs. regra fixa",
              f"{B['uplift_ts_vs_baseline_rel']:+.1%}",
              delta=f"{B['uplift_ts_vs_baseline']:+.2%} em pontos de conversão")
    c2.metric("Eventos avaliados", f"{B['params']['n_events']:,}".replace(",", "."))

    st.caption(
        f"Barras verticais = desvio entre as {B['params']['n_seeds']} seeds. "
        f"Baseline = regra fixa legada (`{B['baseline']['fixed_arm']}`), o contrafactual "
        "do que a instituição fazia antes da personalização."
    )

    with st.expander("Limitações da avaliação — leia antes de citar o número"):
        st.markdown(
            "- O log da base Kaggle é **observacional**, não randomizado: os braços "
            "aparecem com frequências desiguais (`cellular` ~13%, `telephone` ~7% cada). "
            "O estimador de replay pressupõe log aleatório, então o efeito do braço está "
            "parcialmente confundido com o perfil de quem o recebeu.\n"
            "- O uplift medido é uma estimativa **offline**; confirmação exigiria teste "
            "online com alocação aleatória.\n"
            "- A base reflete campanhas de um banco português entre 2008 e 2013 — as "
            "taxas absolutas não se transferem para outro mercado. O que se demonstra "
            "é o **método**."
        )
