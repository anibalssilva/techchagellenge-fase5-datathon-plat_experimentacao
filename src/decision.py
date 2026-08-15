"""
NudgeFinance — núcleo de decisão compartilhado.

Concentra a leitura das políticas treinadas (models/policies.json) e a regra de
recomendação usada tanto pela API (api/main.py) quanto pela plataforma de
experimentação (app/streamlit_app.py). Uma única implementação evita que o
guardrail e o serving do posterior divirjam entre os dois canais.

Serving em modo explotação: usa a média do posterior, determinística e
auditável. Em produção online, a amostragem Thompson substituiria essa linha
para manter exploração contínua — a diferença está isolada em `_score`.

Posicionamento responsável: apoio à decisão de comunicação. Não recomenda
comprar, vender ou manter produto financeiro algum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.segments import resolve_segment, segment_key

POLICIES_PATH = Path(__file__).resolve().parents[1] / "models" / "policies.json"

# Guardrail de fadiga de contato — limiar derivado do log, não arbitrado.
# Na base Kaggle a conversão cai monotonicamente com `campaign`: 13,0% no
# primeiro contato contra 4,3% no oitavo. Em 8 contatos a taxa esperada passa a
# ser inferior a METADE da taxa global (11,3%), ponto a partir do qual insistir
# não se justifica e o sistema recomenda suprimir o contato.
FATIGUE_SUPPRESS_THRESHOLD = 8

DEFAULT_POLICY = "thompson_sampling"


class PolicyUnavailable(RuntimeError):
    """As políticas treinadas não estão disponíveis em disco."""


def load_policies(path: Path | None = None) -> dict:
    p = path or POLICIES_PATH
    if not p.exists():
        raise PolicyUnavailable(
            "Políticas não treinadas. Execute `python -m src.train` antes."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def available_policies(bundle: dict) -> list[str]:
    """Todas as políticas servíveis: segmentadas + contextuais."""
    return list(bundle["policies"]) + list(bundle.get("contextual_policies", {}))


def is_contextual(bundle: dict, policy: str) -> bool:
    return policy in bundle.get("contextual_policies", {})


def _recommend_contextual(bundle: dict, policy: str, perfil: dict) -> dict:
    """Decisão de uma política contextual.

    O braço vem de theta_a . x, onde x é o vetor com TODAS as variáveis do
    cliente. Diferente da política segmentada, não há célula: combinações nunca
    observadas no log são cobertas por generalização dos pesos.
    """
    from src.features import encode

    snap = bundle["contextual_policies"][policy]
    theta = np.asarray(snap["theta"], dtype=float)
    x = encode(**perfil)
    scores = np.clip(theta @ x, 0.0, 1.0)

    arm = int(np.argmax(scores))
    nome = snap["arm_names"][arm]
    canal, dia = nome.split("|")

    # Features ativas de maior peso — a explicação da escolha contextual.
    nomes = bundle.get("feature_names", [])
    contribs = theta[arm] * x
    ativos = [(nomes[i] if i < len(nomes) else f"f{i}", contribs[i])
              for i in np.argsort(-np.abs(contribs))[:3] if x[i] != 0]

    reason_codes = [f"CONTEXTO_COMPLETO: {len(x)} features do cliente"]
    if ativos:
        detalhe = ", ".join(f"{n} ({c:+.3f})" for n, c in ativos)
        reason_codes.append(f"PESOS_DOMINANTES: {detalhe}")
    reason_codes.append(
        f"PREDICAO: {nome} com conversão estimada {scores[arm]:.2%}"
    )
    return {
        "policy": policy,
        "segment_requested": "—",
        "segment_effective": "modelo contextual (sem célula)",
        "action": "contact",
        "recommended_arm": nome,
        "channel": canal,
        "day_of_week": dia,
        "estimated_conversion": round(float(scores[arm]), 4),
        "guardrail_triggered": False,
        "reason_codes": reason_codes,
        "disclaimer": DISCLAIMER,
    }


def _segment_snapshot(bundle: dict, policy: str, seg_key: str) -> tuple[str, dict]:
    """Resolve o segmento (com fallback hierárquico) e devolve seu snapshot."""
    segmentos = bundle["policies"][policy]["segments"]
    efetivo = resolve_segment(seg_key, segmentos)
    return efetivo, segmentos[efetivo]


def _score(snapshot: dict, bundle: dict) -> np.ndarray:
    """Pontuação por braço no serving. Determinística e auditável.

    Sempre uma **média de posterior encolhida** para a taxa global do braço —
    nunca a média empírica crua da célula. A distinção importa: no segmento
    `success`, o UCB1 chega a ter 1 seleção em alguns braços, e a média crua
    reportava 100% de conversão a partir de uma única observação. Além de ser
    um número indefensável de exibir, o argmax passava a escolher o braço que
    teve uma conversão de sorte.

    Para o Thompson o posterior já embute o prior hierárquico, então basta
    alpha/(alpha+beta). Para Epsilon-Greedy e UCB1, que não mantêm posterior,
    aplica-se a mesma forma empírico-bayesiana:

        (conversões + κ·p_global) / (seleções + κ)

    que é exatamente o posterior de Beta(κ·p + r, κ·(1−p) + n − r). Com isso
    todas as políticas são servidas sob a mesma regra, e uma célula sem dados
    devolve a taxa global em vez de 0% ou 100%.

    A exploração de cada algoritmo (ε aleatório, bônus do UCB, amostragem do
    posterior) é comportamento de *treino*; no serving expõe-se a melhor
    estimativa determinística.
    """
    if "alphas" in snapshot and "betas" in snapshot:
        a = np.asarray(snapshot["alphas"], dtype=float)
        b = np.asarray(snapshot["betas"], dtype=float)
        return a / (a + b)

    contagens = np.asarray(snapshot["counts"], dtype=float)
    conversoes = np.asarray(snapshot["rewards"], dtype=float)
    p = np.asarray(
        bundle.get("global_arm_rates") or [0.0] * len(contagens), dtype=float
    )
    kappa = float(bundle.get("kappa_prior", 40.0))
    return (conversoes + kappa * p) / (contagens + kappa)


def _suprimir(policy: str, chave: str, campaign: int) -> dict:
    """Resposta do guardrail de fadiga.

    Suprime o contato em vez de trocar o canal: trocar seria inócuo, já que o
    celular domina o ranking em todos os segmentos e mascarar o telefone nunca
    mudaria o argmax — o reason code apareceria sem que a decisão mudasse.
    """
    return {
        "policy": policy,
        "segment_requested": chave,
        "segment_effective": chave,
        "action": "suppress",
        "recommended_arm": None,
        "channel": None,
        "day_of_week": None,
        "estimated_conversion": None,
        "guardrail_triggered": True,
        "reason_codes": [
            f"GUARDRAIL_FADIGA: {campaign} contatos nesta campanha — conversão "
            f"esperada abaixo de metade da taxa global; contato suprimido"
        ],
        "disclaimer": DISCLAIMER,
    }


def recommend(bundle: dict, *, age: int, poutcome: str = "nonexistent",
              campaign: int = 1, job: str = "unknown", marital: str = "unknown",
              education: str = "unknown", previous: int = 0, pdays: int = 999,
              policy: str = DEFAULT_POLICY) -> dict:
    """Recomenda canal × dia para um cliente, sob uma política escolhida.

    Políticas segmentadas usam idade, poutcome e fadiga (a chave do segmento);
    políticas contextuais usam adicionalmente profissão, estado civil,
    escolaridade e histórico de contatos.
    """
    if policy not in available_policies(bundle):
        raise KeyError(
            f"Política '{policy}' não existe. Disponíveis: {available_policies(bundle)}"
        )

    perfil_completo = dict(age=age, job=job, marital=marital, education=education,
                           poutcome=poutcome, campaign=campaign,
                           previous=previous, pdays=pdays)

    # O guardrail antecede a escolha do braço em qualquer família de política:
    # é decisão de *se* abordar, não de *como*.
    if campaign >= FATIGUE_SUPPRESS_THRESHOLD:
        return _suprimir(policy, segment_key(age, poutcome, campaign), campaign)

    if is_contextual(bundle, policy):
        return _recommend_contextual(bundle, policy, perfil_completo)

    chave = segment_key(age, poutcome, campaign)
    efetivo, snap = _segment_snapshot(bundle, policy, chave)

    reason_codes: list[str] = []
    if efetivo != chave:
        reason_codes.append(
            f"SEGMENTO_COLAPSADO: '{chave}' tem volume insuficiente para posterior "
            f"próprio; decidido pelo segmento '{efetivo}'"
        )
    else:
        reason_codes.append(f"SEGMENTO: {efetivo}")

    scores = _score(snap, bundle)
    arm = int(np.argmax(scores))
    nome = snap["arm_names"][arm]
    canal, dia = nome.split("|")

    reason_codes.append(
        f"POSTERIOR: {nome} com conversão estimada {scores[arm]:.2%} "
        f"({snap['counts'][arm]} seleções no replay)"
    )
    if poutcome == "success":
        reason_codes.append("CONTEXTO: sucesso em campanha anterior (propensão elevada)")
    if campaign >= FATIGUE_SUPPRESS_THRESHOLD - 3:
        reason_codes.append(
            f"ATENÇÃO: {campaign} contatos — a {FATIGUE_SUPPRESS_THRESHOLD}º "
            "abordagem o guardrail suprime o contato"
        )

    return {
        "policy": policy,
        "segment_requested": chave,
        "segment_effective": efetivo,
        "action": "contact",
        "recommended_arm": nome,
        "channel": canal,
        "day_of_week": dia,
        "estimated_conversion": round(float(scores[arm]), 4),
        "guardrail_triggered": False,
        "reason_codes": reason_codes,
        "disclaimer": DISCLAIMER,
    }


def compare(bundle: dict, **perfil) -> dict:
    """Decisão de TODAS as políticas para o mesmo cliente, lado a lado.

    É o núcleo da plataforma de experimentação: expõe onde as políticas
    divergem para um mesmo perfil, tornando o trade-off entre exploração e
    explotação observável em vez de abstrato. Inclui as duas famílias — as
    segmentadas, que decidem por célula, e as contextuais, que decidem por
    vetor de features com todas as variáveis do cliente.
    """
    saida = {
        p: recommend(bundle, policy=p, **perfil)
        for p in available_policies(bundle)
    }
    age = perfil["age"]
    poutcome = perfil.get("poutcome", "nonexistent")
    campaign = perfil.get("campaign", 1)

    # Baseline entra na comparação como a regra fixa legada, sem personalização.
    regra = bundle["baseline"]["fixed_arm"]
    canal, dia = regra.split("|")
    saida["baseline"] = {
        "policy": "baseline",
        "segment_requested": segment_key(age, poutcome, campaign),
        "segment_effective": "—",
        "action": "contact",
        "recommended_arm": regra,
        "channel": canal,
        "day_of_week": dia,
        "estimated_conversion": bundle["metrics"]["baseline"],
        "guardrail_triggered": False,
        "reason_codes": [f"REGRA_FIXA: sempre {regra}, sem personalização"],
        "disclaimer": DISCLAIMER,
    }

    bracos = {v["recommended_arm"] for v in saida.values() if v["recommended_arm"]}
    saida["_meta"] = {
        "distinct_arms": len(bracos),
        "policies_diverge": len(bracos) > 1,
    }
    return saida


DISCLAIMER = (
    "Apoio à decisão de comunicação; não constitui recomendação de investimento."
)
