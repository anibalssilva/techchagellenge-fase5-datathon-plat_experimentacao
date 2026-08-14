"""Testes dos algoritmos de bandit e do replay off-policy."""

from __future__ import annotations

import numpy as np
import pytest

from src.bandits import (UCB1, Baseline, EpsilonGreedy, SegmentedBandit,
                         ThompsonSampling, replay_evaluation,
                         replay_evaluation_segmented)

N_ARMS = 4
BRACO_OTIMO = 2
PROBS = np.array([0.05, 0.10, 0.40, 0.08])  # braço 2 é claramente o melhor


def _log_aleatorio(n: int, seed: int = 0):
    """Log gerado por política uniformemente aleatória — condição sob a qual o
    estimador de replay (Li et al., 2011) é não-viesado."""
    rng = np.random.default_rng(seed)
    arms = rng.integers(0, N_ARMS, n)
    rewards = (rng.random(n) < PROBS[arms]).astype(int)
    return arms, rewards


class TestConvergencia:
    @pytest.mark.parametrize("cls,kw", [
        (ThompsonSampling, {}),
        (EpsilonGreedy, {"epsilon": 0.1}),
        (UCB1, {"c": 1.0}),
    ])
    def test_encontra_o_braco_otimo(self, cls, kw):
        """Com log suficiente, a política deve concentrar no braço ótimo."""
        arms, rewards = _log_aleatorio(40_000)
        p = cls(N_ARMS, seed=42, **kw)
        replay_evaluation(p, arms, rewards)
        assert int(np.argmax(p.estimated_means)) == BRACO_OTIMO

    def test_adaptativo_supera_regra_fixa(self):
        """Requisito da Etapa 3: o adaptativo tem de superar o baseline."""
        arms, rewards = _log_aleatorio(40_000)
        ts = ThompsonSampling(N_ARMS, seed=42)
        r_ts = replay_evaluation(ts, arms, rewards)
        # Regra fixa presa a um braço ruim — o contrafactual legado.
        fixo = Baseline(N_ARMS, fixed_arm=0, seed=42)
        r_fixo = replay_evaluation(fixo, arms, rewards)
        assert r_ts["conversion_rate"] > r_fixo["conversion_rate"]


class TestThompsonPriors:
    def test_prior_escalar_e_uniforme_por_padrao(self):
        ts = ThompsonSampling(N_ARMS)
        assert np.allclose(ts.alpha0, 1.0)
        assert np.allclose(ts.beta0, 1.0)

    def test_prior_vetorial_por_braco(self):
        """Shrinkage hierárquico exige prior distinto por braço."""
        a0 = np.array([10.0, 1.0, 5.0, 2.0])
        b0 = np.array([90.0, 9.0, 45.0, 18.0])
        ts = ThompsonSampling(N_ARMS, alpha0=a0, beta0=b0)
        assert np.allclose(ts.alphas, a0)  # sem dados, posterior = prior
        assert np.allclose(ts.betas, b0)

    def test_prior_informativo_domina_com_poucos_dados(self):
        """Um segmento raso deve decidir como o prior manda, não pelo ruído."""
        # Prior aponta fortemente para o braço 3.
        a0 = np.array([1.0, 1.0, 1.0, 50.0])
        b0 = np.array([50.0, 50.0, 50.0, 1.0])
        ts = ThompsonSampling(N_ARMS, alpha0=a0, beta0=b0, seed=1)
        ts.update(0, 1.0)  # uma única observação positiva no braço 0
        assert int(np.argmax(ts.alphas / (ts.alphas + ts.betas))) == 3

    def test_snapshot_e_serializavel(self):
        import json
        ts = ThompsonSampling(N_ARMS, alpha0=np.full(N_ARMS, 2.0))
        json.dumps(ts.snapshot())  # não pode levantar


class TestSegmentedBandit:
    def test_segmentos_aprendem_de_forma_independente(self):
        sb = SegmentedBandit(["a", "b"], N_ARMS, ThompsonSampling, seed=7)
        sb.update("a", 0, 1.0)
        assert sb.policies["a"].counts[0] == 1
        assert sb.policies["b"].counts[0] == 0

    def test_replay_segmentado_atribui_ao_segmento_certo(self):
        arms, rewards = _log_aleatorio(2_000, seed=3)
        segs = np.array(["a" if i % 2 == 0 else "b" for i in range(len(arms))])
        sb = SegmentedBandit(["a", "b"], N_ARMS, ThompsonSampling, seed=7)
        r = replay_evaluation_segmented(sb, segs, arms, rewards)
        assert r["matched_events"] > 0
        assert set(r["by_segment"]) <= {"a", "b"}
        total = sum(d["matched"] for d in r["by_segment"].values())
        assert total == r["matched_events"]

    def test_seeds_distintos_por_segmento(self):
        """Segmentos não podem explorar em sincronia — criaria correlação espúria."""
        sb = SegmentedBandit(["a", "b"], N_ARMS, ThompsonSampling, seed=7)
        escolhas_a = [sb.select_arm("a") for _ in range(50)]
        escolhas_b = [sb.select_arm("b") for _ in range(50)]
        assert escolhas_a != escolhas_b


class TestReplay:
    def test_so_aprende_quando_o_braco_coincide(self):
        """O replay descarta eventos sem coincidência — é o preço da estimativa
        não-viesada."""
        arms = np.array([0, 1, 2, 3] * 50)
        rewards = np.ones(200)
        fixo = Baseline(N_ARMS, fixed_arm=1)
        r = replay_evaluation(fixo, arms, rewards)
        assert r["matched_events"] == 50           # só os eventos do braço 1
        assert fixo.counts[1] == 50
        assert fixo.counts.sum() == 50             # nenhum outro braço atualizado
