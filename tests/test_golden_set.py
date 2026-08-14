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
