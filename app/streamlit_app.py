"""
NudgeFinance — plataforma de experimentação para o usuário final.

Interface Streamlit sobre a política Thompson Sampling treinada em
src/train.py. Permite submeter um perfil de cliente, obter a recomendação
de canal × dia com reason codes, inspecionar o posterior aprendido por braço
e comparar as políticas avaliadas por offline replay.

A decisão vem de src/decision.py — o mesmo núcleo que a API serve —, então
o que se testa aqui é exatamente o que a API responde.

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

from src.decision import FATIGUE_THRESHOLD, PolicyUnavailable, load_policy, recommend

# Paleta validada (modo claro): categórico slot 1/2, mais tinta de chrome.
AZUL, LARANJA = "#2a78d6", "#eb6834"
TINTA_SEC, GRADE = "#52514e", "#e1e0d9"

DIA_PT = {
    "mon": "segunda-feira",
    "tue": "terça-feira",
    "wed": "quarta-feira",
    "thu": "quinta-feira",
    "fri": "sexta-feira",
}
CANAL_PT = {"cellular": "celular", "telephone": "telefone fixo"}

POLITICA_PT = {
    "baseline": "Baseline (regra fixa)",
    "epsilon_greedy": "Epsilon-Greedy",
    "ucb1": "UCB1",
    "thompson_sampling": "Thompson Sampling",
}

# Perfis do Golden Set (README, Etapa 4) — casos de teste com um clique.
PERFIS = {
    "Jovem digital": dict(age=26, job="student", marital="single",
                          education="university.degree", poutcome="nonexistent", campaign=1),
    "Profissional com sucesso anterior": dict(age=34, job="technician", marital="married",
                                              education="professional.course",
                                              poutcome="success", campaign=2),
    "Aposentado": dict(age=71, job="retired", marital="married",
                       education="basic.4y", poutcome="nonexistent", campaign=2),
    "Cliente fatigado (8 contatos)": dict(age=45, job="admin.", marital="divorced",
                                          education="high.school",
                                          poutcome="failure", campaign=8),
    "Gestora": dict(age=52, job="management", marital="married",
                    education="university.degree", poutcome="success", campaign=3),
}

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MARITALS = ["single", "married", "divorced", "unknown"]
EDUCATIONS = ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
              "professional.course", "university.degree", "unknown"]
POUTCOMES = ["nonexistent", "failure", "success"]


st.set_page_config(page_title="NudgeFinance — Experimentação Adaptativa",
                   page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False)
def _policy() -> dict:
    return load_policy()


try:
    policy = _policy()
except PolicyUnavailable as exc:
    st.error(f"{exc}\n\nRode `python -m src.train` para gerar `models/policy.json`.")
    st.stop()


st.title("🎯 NudgeFinance")
st.caption(
    "Plataforma de experimentação adaptativa — Multi-Armed Bandit decide **como e quando** "
    "abordar cada cliente (canal × dia da semana). Apoio à decisão de *comunicação*: "
    "não recomenda comprar, vender ou manter produtos financeiros."
)

aba_rec, aba_politica, aba_comp = st.tabs(
    ["Recomendação", "Política aprendida", "Comparação de políticas"]
)


# ─────────────────────────── Recomendação ───────────────────────────
with aba_rec:
    col_form, col_res = st.columns([1, 1.3], gap="large")

    with col_form:
        st.subheader("Perfil do cliente")

        perfil = st.selectbox(
            "Carregar um caso do Golden Set",
            ["— personalizado —", *PERFIS],
            help="Perfis de teste do README (Etapa 4), incluindo o caso que aciona o guardrail.",
        )
        base = PERFIS.get(perfil, dict(age=34, job="technician", marital="married",
                                       education="professional.course",
                                       poutcome="nonexistent", campaign=1))

        age = st.slider("Idade", 18, 100, base["age"])
        job = st.selectbox("Profissão", JOBS, index=JOBS.index(base["job"]))
        marital = st.selectbox("Estado civil", MARITALS,
                               index=MARITALS.index(base["marital"]))
        education = st.selectbox("Escolaridade", EDUCATIONS,
                                 index=EDUCATIONS.index(base["education"]))
        poutcome = st.selectbox("Resultado da campanha anterior", POUTCOMES,
                                index=POUTCOMES.index(base["poutcome"]))
        campaign = st.number_input("Contatos nesta campanha", 1, 50, base["campaign"],
                                   help=f"A partir de {FATIGUE_THRESHOLD} o guardrail "
                                        "de fadiga restringe o canal.")

    with col_res:
        st.subheader("Recomendação")
        r = recommend(policy, campaign=int(campaign), poutcome=poutcome)

        # Hero: o par canal × dia é a decisão; `st.metric` trunca nomes longos
        # de dia ("quarta-feira"), então vai como texto.
        st.markdown(
            f"<div style='font-size:2.3rem;line-height:1.2;font-weight:600;'>"
            f"{CANAL_PT.get(r['channel'], r['channel'])}"
            f"<span style='color:{TINTA_SEC};font-weight:400;'> · </span>"
            f"{DIA_PT.get(r['day_of_week'], r['day_of_week'])}</div>"
            f"<div style='color:{TINTA_SEC};font-size:0.9rem;margin-top:.2rem;'>"
            f"braço <code>{r['recommended_arm']}</code></div>",
            unsafe_allow_html=True,
        )
        st.metric("Conversão estimada do braço", f"{r['estimated_conversion']:.1%}")

        if r["guardrail_triggered"]:
            st.warning("⚠️ **Guardrail de fadiga acionado** — o cliente já recebeu "
                       f"{campaign} contatos nesta campanha, então a escolha ficou "
                       "restrita ao canal menos intrusivo.")

        st.markdown("**Reason codes**")
        for rc in r["reason_codes"]:
            st.markdown(f"- `{rc}`")

        st.caption(r["disclaimer"])

        with st.expander("Resposta JSON (idêntica à do endpoint `POST /recommend`)"):
            st.json(r)


# ─────────────────────────── Política aprendida ───────────────────────────
with aba_politica:
    st.subheader("Posterior por braço")
    st.caption(
        "Conversão estimada de cada braço `canal|dia` e quantas vezes o replay o "
        "selecionou. Braços com poucas seleções têm estimativa menos confiável."
    )

    arms = pd.DataFrame({
        "braço": policy["arm_names"],
        "conversão": policy["estimated_means"],
        "seleções": policy["counts"],
        "conversões": policy["rewards"],
    })
    arms["canal"] = arms["braço"].str.split("|").str[0].map(CANAL_PT)
    arms["rótulo"] = arms["conversão"].map(lambda v: f"{v:.1%}")
    arms["conversões"] = arms["conversões"].astype(int)
    arms = arms.sort_values("conversão", ascending=False)

    # Folga à direita para os rótulos diretos não estourarem o eixo.
    limite_x = float(max(arms["conversão"])) * 1.18
    # `sort="-x"` não se propaga em gráfico de camadas: fixa a ordem explícita.
    ordem = arms["braço"].tolist()

    base_chart = alt.Chart(arms).encode(
        y=alt.Y("braço:N", sort=ordem, title=None,
                axis=alt.Axis(labelColor=TINTA_SEC, domainColor=GRADE, ticks=False,
                              labelOverlap=False, labelFontSize=12)),
    )
    barras = base_chart.mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("conversão:Q", title="conversão estimada",
                scale=alt.Scale(domain=[0, limite_x], nice=False),
                axis=alt.Axis(format="%", grid=True, gridColor=GRADE,
                              labelColor=TINTA_SEC, domain=False, tickCount=5)),
        color=alt.Color("canal:N",
                        scale=alt.Scale(domain=list(CANAL_PT.values()),
                                        range=[AZUL, LARANJA]),
                        legend=alt.Legend(title="canal", orient="top",
                                          labelColor=TINTA_SEC, titleColor=TINTA_SEC)),
        tooltip=[alt.Tooltip("braço:N"), alt.Tooltip("canal:N"),
                 alt.Tooltip("conversão:Q", format=".2%"),
                 alt.Tooltip("seleções:Q"), alt.Tooltip("conversões:Q")],
    )
    rotulos = base_chart.mark_text(align="left", dx=6, color=TINTA_SEC).encode(
        x=alt.X("conversão:Q"), text="rótulo:N"
    )
    st.altair_chart((barras + rotulos).properties(height=36 * len(arms))
                    .configure_view(strokeWidth=0), use_container_width=True)

    st.dataframe(
        arms[["braço", "canal", "conversão", "seleções", "conversões"]]
        .style.format({"conversão": "{:.2%}", "seleções": "{:d}", "conversões": "{:d}"}),
        use_container_width=True, hide_index=True,
    )

    prior = policy.get("prior", {})
    st.caption(
        f"Prior Beta({prior.get('alpha0', 1):.0f},{prior.get('beta0', 1):.0f}) "
        f"· {policy['params']['n_events']:,} eventos · "
        f"avaliação: {policy['params']['eval_method']}".replace(",", ".")
    )


# ─────────────────────────── Comparação ───────────────────────────
with aba_comp:
    st.subheader("Baseline vs. políticas adaptativas")
    st.caption(
        "Conversão média por offline replay (Li et al., 2011): a política só observa "
        "a recompensa quando escolhe o braço registrado no log — estimativa não-viesada, "
        "sem dados sintéticos."
    )

    metrics = policy.get("metrics", {})
    comp = pd.DataFrame({
        "política": [POLITICA_PT.get(k, k) for k in metrics],
        "conversão": list(metrics.values()),
    })
    comp["rótulo"] = comp["conversão"].map(lambda v: f"{v:.2%}")

    eixo = alt.Chart(comp).encode(
        x=alt.X("política:N", sort="-y", title=None,
                axis=alt.Axis(labelAngle=0, labelColor=TINTA_SEC,
                              domainColor=GRADE, ticks=False)),
    )
    col = eixo.mark_bar(cornerRadiusEnd=4, size=52, color=AZUL).encode(
        y=alt.Y("conversão:Q", title="conversão média",
                axis=alt.Axis(format="%", grid=True, gridColor=GRADE,
                              labelColor=TINTA_SEC, domain=False, tickCount=5)),
        tooltip=[alt.Tooltip("política:N"), alt.Tooltip("conversão:Q", format=".2%")],
    )
    txt = eixo.mark_text(dy=-8, color=TINTA_SEC).encode(
        y=alt.Y("conversão:Q"), text="rótulo:N"
    )
    st.altair_chart((col + txt).properties(height=300)
                    .configure_view(strokeWidth=0), use_container_width=True)

    if {"thompson_sampling", "baseline"} <= metrics.keys():
        ts, bl = metrics["thompson_sampling"], metrics["baseline"]
        st.metric("Uplift Thompson vs. Baseline", f"{(ts - bl) / bl:+.1%}",
                  delta=f"{ts - bl:+.2%} em pontos de conversão")
        st.caption(
            f"A regra fixa legada (`{policy['params']['baseline_fixed_arm']}`) converte "
            f"{bl:.2%}; o Thompson Sampling concentra tráfego nos braços de maior "
            f"conversão e chega a {ts:.2%}."
        )
