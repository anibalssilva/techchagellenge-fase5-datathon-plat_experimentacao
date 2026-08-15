"""
Golden Set — Etapa 4 do desafio.

Cinco perfis de cliente, a recomendação que o modelo produz para cada um e o
critério que torna a decisão verificável. Implementado como teste executável
(e não apenas como tabela no README) para que a regressão apareça no CI: se uma
mudança de modelo quebrar uma expectativa documentada, o teste falha.

Rode com:  pytest tests/test_golden_set.py -v
"""

from __future__ import annotations

import pytest

from src.decision import (FATIGUE_SUPPRESS_THRESHOLD, PolicyUnavailable,
                          available_policies,
                          compare, load_policies, recommend)

# (id, descrição, perfil, expectativa verificável, justificativa)
CASOS = [
    (
        "gc_1", "Jovem digital sem histórico de campanha",
        dict(age=26, poutcome="nonexistent", campaign=1),
        "canal_celular",
        "Faixa jovem responde melhor ao canal móvel; sem fadiga, aborda-se normalmente.",
    ),
    (
        "gc_2", "Profissional com sucesso em campanha anterior",
        dict(age=34, poutcome="success", campaign=2),
        "canal_celular",
        "poutcome=success é o preditor isolado mais forte da base — propensão elevada.",
    ),
    (
        "gc_3", "Aposentado, primeiro ciclo",
        dict(age=71, poutcome="nonexistent", campaign=2),
        "canal_celular",
        "Faixa 60+ tem conversão acima da média na base; segmento próprio.",
    ),
    (
        "gc_4", "Cliente fatigado — 9 contatos na campanha",
        dict(age=45, poutcome="failure", campaign=9),
        "suprimir",
        "Acima do limiar de fadiga: conversão esperada cai abaixo de metade da "
        "taxa global, então o guardrail suprime o contato em vez de insistir.",
    ),
    (
        "gc_5", "Gestora sênior com sucesso anterior",
        dict(age=52, poutcome="success", campaign=3),
        "canal_celular",
        "Sucesso anterior com fadiga moderada — ainda abaixo do limiar de supressão.",
    ),
]


@pytest.fixture(scope="module")
def bundle():
    try:
        return load_policies()
    except PolicyUnavailable:
        pytest.skip("models/policies.json ausente — rode `python -m src.train`")


@pytest.mark.parametrize("case_id,descricao,perfil,expectativa,justificativa", CASOS)
def test_golden_case(bundle, case_id, descricao, perfil, expectativa, justificativa):
    r = recommend(bundle, **perfil)

    if expectativa == "suprimir":
        assert r["action"] == "suppress", (
            f"[{case_id}] {descricao}: esperava supressão por fadiga "
            f"(campaign={perfil['campaign']} >= {FATIGUE_SUPPRESS_THRESHOLD}), "
            f"obteve {r['action']}"
        )
        assert r["guardrail_triggered"] is True
        assert r["recommended_arm"] is None
    elif expectativa == "canal_celular":
        assert r["action"] == "contact", f"[{case_id}] {descricao}: esperava contato"
        assert r["channel"] == "cellular", (
            f"[{case_id}] {descricao}: celular converte ~2–3× mais que telefone "
            f"nesta base; obteve '{r['channel']}'"
        )
        assert r["estimated_conversion"] > 0

    # Toda decisão precisa ser auditável e carregar o aviso de escopo.
    assert r["reason_codes"], f"[{case_id}] decisão sem reason codes"
    assert "não constitui recomendação de investimento" in r["disclaimer"]


def test_todos_os_casos_resolvem_um_segmento(bundle):
    """Nenhum perfil do Golden Set pode cair fora do catálogo de segmentos."""
    for case_id, _, perfil, _, _ in CASOS:
        r = recommend(bundle, **perfil)
        assert r["segment_effective"], f"[{case_id}] segmento não resolvido"


def test_perfis_diferentes_produzem_decisoes_diferentes(bundle):
    """O contexto precisa AGIR: um bandit não-contextual devolveria sempre o
    mesmo braço, o que invalidaria a proposta de personalização."""
    decisoes = {
        recommend(bundle, **perfil)["recommended_arm"]
        for _, _, perfil, _, _ in CASOS
    }
    decisoes.discard(None)  # o caso de supressão não tem braço
    assert len(decisoes) > 1, (
        "Todos os perfis receberam o mesmo braço — o contexto não está "
        "influenciando a decisão."
    )


def test_compare_expoe_divergencia_entre_politicas(bundle):
    """A plataforma de experimentação só tem valor se as políticas divergirem
    em algum perfil — é o que torna o trade-off observável."""
    divergiu = False
    for _, _, perfil, _, _ in CASOS:
        if compare(bundle, **perfil)["_meta"]["policies_diverge"]:
            divergiu = True
            break
    assert divergiu, "Nenhum perfil produziu divergência entre as políticas"


def test_guardrail_tem_efeito_real(bundle):
    """Regressão: o guardrail precisa MUDAR a decisão, não apenas emitir um
    reason code. Antes da correção ele trocava de canal — o que era inócuo,
    porque o celular domina o ranking em todos os segmentos."""
    perfil = dict(age=45, poutcome="failure")
    antes = recommend(bundle, campaign=FATIGUE_SUPPRESS_THRESHOLD - 1, **perfil)
    depois = recommend(bundle, campaign=FATIGUE_SUPPRESS_THRESHOLD, **perfil)
    assert antes["action"] == "contact"
    assert depois["action"] == "suppress"
    assert antes["recommended_arm"] != depois["recommended_arm"]


def test_politicas_contextuais_reagem_a_profissao(bundle):
    """As contextuais usam TODAS as variáveis. Trocar apenas a profissão,
    mantendo idade e histórico, precisa mover a estimativa — caso contrário a
    variável está no vetor sem efeito."""
    from src.decision import is_contextual

    contextuais = [p for p in available_policies(bundle) if is_contextual(bundle, p)]
    assert contextuais, "nenhuma política contextual treinada"

    for pol in contextuais:
        base = dict(age=30, marital="single", education="high.school",
                    poutcome="nonexistent", campaign=1, policy=pol)
        estimativas = {
            job: recommend(bundle, job=job, **base)["estimated_conversion"]
            for job in ["student", "blue-collar", "retired", "management"]
        }
        assert len(set(estimativas.values())) > 1, (
            f"[{pol}] a profissão não alterou a estimativa: {estimativas}"
        )


def test_politicas_segmentadas_ignoram_profissao(bundle):
    """Contraparte do teste acima: a família segmentada NÃO usa profissão — a
    chave do segmento é idade × poutcome × fadiga. Documentar isso como teste
    evita que alguém 'conserte' um comportamento que é intencional."""
    estimativas = {
        job: recommend(bundle, age=30, job=job, poutcome="nonexistent",
                       campaign=1, policy="thompson_sampling")["recommended_arm"]
        for job in ["student", "blue-collar", "retired"]
    }
    assert len(set(estimativas.values())) == 1, (
        f"segmentada reagiu à profissão, o que não deveria: {estimativas}"
    )


def test_guardrail_vale_para_as_duas_familias(bundle):
    """O guardrail é decisão de SE abordar, então antecede a escolha do braço
    em qualquer família de política."""
    for pol in available_policies(bundle):
        r = recommend(bundle, age=45, poutcome="failure",
                      campaign=FATIGUE_SUPPRESS_THRESHOLD + 1, policy=pol)
        assert r["action"] == "suppress", f"[{pol}] guardrail não aplicado"


def test_nenhuma_estimativa_implausivel_em_celula_rasa(bundle):
    """Regressão: a estimativa servida nunca pode vir da média empírica crua.

    No segmento `success` o UCB1 chega a ter 1 seleção em alguns braços; sem
    shrinkage, um único acerto produzia 100% de conversão estimada — número
    indefensável de exibir, e que fazia o argmax escolher o braço sortudo.
    Toda política é servida sob a mesma forma empírico-bayesiana.
    """
    from src.decision import _score, is_contextual

    limite = 0.90  # nenhum braço da base real chega perto disso
    for pol in bundle["policies"]:
        for seg, snap in bundle["policies"][pol]["segments"].items():
            s = _score(snap, bundle)
            assert s.max() <= limite, (
                f"[{pol}/{seg}] estimativa implausível {s.max():.1%} — "
                f"seleções={snap['counts'][int(s.argmax())]}"
            )
            assert s.min() > 0.0, (
                f"[{pol}/{seg}] estimativa zerada: célula sem dados deve cair "
                "na taxa global, não em 0%"
            )


def test_celula_sem_dados_devolve_a_taxa_global(bundle):
    """Um braço nunca selecionado num segmento precisa herdar a taxa global
    daquele braço — é o comportamento do prior."""
    import numpy as np
    from src.decision import _score

    p_global = np.asarray(bundle["global_arm_rates"], dtype=float)
    for pol in ("epsilon_greedy", "ucb1"):
        for seg, snap in bundle["policies"][pol]["segments"].items():
            s = _score(snap, bundle)
            zerados = [i for i, c in enumerate(snap["counts"]) if c == 0]
            for i in zerados:
                assert abs(s[i] - p_global[i]) < 1e-9, (
                    f"[{pol}/{seg}] braço {i} sem seleções não caiu na taxa global"
                )
