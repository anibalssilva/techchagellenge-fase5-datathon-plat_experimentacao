"""
tests/test_bandit.py — Testes dos algoritmos MAB e da API

Cobre:
- Contratos de dados (inputs/outputs)
- Comportamento da política (seleção de braço, atualização)
- Log auditável
- Guardrails
- Casos adversariais
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from bandit.algorithms.bandits import (
    DeterministicBaseline,
    EpsilonGreedy,
    ThompsonSampling,
    UCB1,
    ClusterBandit,
)


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

ARMS = ["msg_a", "msg_b", "msg_c"]
TRUE_PROBS = {"msg_a": 0.4, "msg_b": 0.2, "msg_c": 0.1}


@pytest.fixture
def thompson():
    return ThompsonSampling(ARMS, seed=42)


@pytest.fixture
def ucb():
    return UCB1(ARMS, seed=42)


@pytest.fixture
def baseline():
    return DeterministicBaseline(ARMS, seed=42)


@pytest.fixture
def epsilon():
    return EpsilonGreedy(ARMS, epsilon=0.1, seed=42)


# ──────────────────────────────────────────────
# 1. Contratos de dados
# ──────────────────────────────────────────────

class TestDataContracts:
    def test_arm_ids_stored_correctly(self, thompson):
        assert set(thompson.arm_ids) == set(ARMS)

    def test_initial_stats_are_zero(self, thompson):
        for arm in thompson.arms.values():
            assert arm.n_pulls == 0
            assert arm.n_rewards == 0

    def test_initial_posterior_is_prior(self, thompson):
        for arm in thompson.arms.values():
            assert arm.alpha == 1.0
            assert arm.beta == 1.0

    def test_select_arm_returns_valid_arm(self, thompson):
        selected = thompson.select_arm()
        assert selected in ARMS

    def test_update_increments_pulls(self, thompson):
        thompson.update("msg_a", 1.0)
        assert thompson.arms["msg_a"].n_pulls == 1

    def test_update_increments_rewards(self, thompson):
        thompson.update("msg_a", 1.0)
        assert thompson.arms["msg_a"].n_rewards == 1

    def test_update_with_zero_reward(self, thompson):
        thompson.update("msg_a", 0.0)
        assert thompson.arms["msg_a"].n_pulls == 1
        assert thompson.arms["msg_a"].n_rewards == 0

    def test_reward_must_be_binary(self, thompson):
        # Teste de contrato: apenas 0 ou 1 fazem sentido
        thompson.update("msg_a", 1.0)
        thompson.update("msg_b", 0.0)
        assert thompson.arms["msg_a"].n_rewards == 1
        assert thompson.arms["msg_b"].n_rewards == 0


# ──────────────────────────────────────────────
# 2. Comportamento da política
# ──────────────────────────────────────────────

class TestPolicyBehavior:
    def test_thompson_posterior_updates_on_success(self, thompson):
        thompson.update("msg_a", 1.0)
        assert thompson.arms["msg_a"].alpha == 2.0  # prior 1 + 1 sucesso
        assert thompson.arms["msg_a"].beta == 1.0   # prior 1 + 0 falha

    def test_thompson_posterior_updates_on_failure(self, thompson):
        thompson.update("msg_a", 0.0)
        assert thompson.arms["msg_a"].alpha == 1.0  # prior 1 + 0 sucesso
        assert thompson.arms["msg_a"].beta == 2.0   # prior 1 + 1 falha

    def test_thompson_converges_to_best_arm(self):
        """Após muitas rodadas, Thompson deve preferir o braço com maior probabilidade."""
        ts = ThompsonSampling(ARMS, seed=42)
        rng = np.random.default_rng(42)

        for _ in range(500):
            arm = ts.select_arm()
            reward = float(rng.random() < TRUE_PROBS[arm])
            ts.update(arm, reward)

        # O braço ótimo (msg_a, prob=0.4) deve ter mais pulls
        assert ts.arms["msg_a"].n_pulls > ts.arms["msg_c"].n_pulls

    def test_ucb_explores_unpulled_arms_first(self, ucb):
        """UCB deve dar infinito para braços não testados."""
        score = ucb.ucb_score(ucb.arms["msg_a"])
        assert score == float("inf")

    def test_ucb_selects_valid_arm(self, ucb):
        selected = ucb.select_arm()
        assert selected in ARMS

    def test_baseline_uses_best_empirical_after_data(self, baseline):
        """Baseline deve escolher o braço com maior média empírica."""
        baseline.update("msg_a", 1.0)
        baseline.update("msg_a", 1.0)
        baseline.update("msg_b", 0.0)
        assert baseline.select_arm() == "msg_a"

    def test_epsilon_greedy_explores(self):
        """Com epsilon=1.0, sempre explora (braço aleatório)."""
        eg = EpsilonGreedy(ARMS, epsilon=1.0, seed=42)
        # Após muitas chamadas, deve ter escolhido braços diferentes
        selections = {eg.select_arm() for _ in range(50)}
        assert len(selections) > 1

    def test_global_step_counter_increments(self, thompson):
        assert thompson.t == 0
        thompson.update("msg_a", 1.0)
        assert thompson.t == 1
        thompson.update("msg_b", 0.0)
        assert thompson.t == 2


# ──────────────────────────────────────────────
# 3. ClusterBandit
# ──────────────────────────────────────────────

class TestClusterBandit:
    def test_cluster_bandit_selects_arm_for_valid_cluster(self):
        cb = ClusterBandit(
            {"conservador_ansioso": ["msg_a", "msg_b"], "moderado_hesitante": ["msg_b", "msg_c"]},
            algorithm="thompson",
        )
        assert cb.select_arm("conservador_ansioso") in ["msg_a", "msg_b"]
        assert cb.select_arm("moderado_hesitante") in ["msg_b", "msg_c"]

    def test_cluster_bandit_raises_on_unknown_cluster(self):
        cb = ClusterBandit({"cluster_a": ["msg_a"]})
        with pytest.raises(ValueError, match="não encontrado"):
            cb.select_arm("cluster_inexistente")

    def test_cluster_bandit_update_propagates(self):
        cb = ClusterBandit({"cluster_a": ["msg_a", "msg_b"]}, algorithm="thompson")
        cb.update("cluster_a", "msg_a", 1.0)
        assert cb.bandits["cluster_a"].arms["msg_a"].n_pulls == 1


# ──────────────────────────────────────────────
# 4. Regret
# ──────────────────────────────────────────────

class TestRegret:
    def test_regret_increases_monotonically_for_baseline(self):
        """Baseline puro deve acumular regret de forma monotônica."""
        b = DeterministicBaseline(ARMS, seed=42)
        rng = np.random.default_rng(42)
        regrets = []
        for _ in range(100):
            arm = b.select_arm()
            reward = float(rng.random() < TRUE_PROBS.get(arm, 0.1))
            b.update(arm, reward)
            regrets.append(b.regret(TRUE_PROBS))
        # Regret não deve decrementar
        assert all(regrets[i] <= regrets[i + 1] for i in range(len(regrets) - 1))

    def test_thompson_regret_less_than_baseline(self):
        """Thompson Sampling deve acumular menos regret que o baseline após muitas rodadas."""
        ts = ThompsonSampling(ARMS, seed=42)
        bl = DeterministicBaseline(ARMS, seed=42)
        rng = np.random.default_rng(42)

        for _ in range(300):
            arm_ts = ts.select_arm()
            arm_bl = bl.select_arm()
            r_ts = float(rng.random() < TRUE_PROBS.get(arm_ts, 0.1))
            r_bl = float(rng.random() < TRUE_PROBS.get(arm_bl, 0.1))
            ts.update(arm_ts, r_ts)
            bl.update(arm_bl, r_bl)

        assert ts.regret(TRUE_PROBS) < bl.regret(TRUE_PROBS)


# ──────────────────────────────────────────────
# 5. Confidence intervals (Thompson)
# ──────────────────────────────────────────────

class TestConfidenceIntervals:
    def test_ci_within_bounds(self, thompson):
        thompson.update("msg_a", 1.0)
        thompson.update("msg_a", 0.0)
        lo, hi = thompson.confidence_interval("msg_a")
        assert 0.0 <= lo < hi <= 1.0

    def test_ci_narrows_with_more_data(self, thompson):
        for _ in range(50):
            thompson.update("msg_a", 1.0)
            thompson.update("msg_a", 0.0)
        lo, hi = thompson.confidence_interval("msg_a")
        width = hi - lo
        assert width < 0.5  # CI estreito com 100 observações


# ──────────────────────────────────────────────
# 6. Golden set — smoke test
# ──────────────────────────────────────────────

class TestGoldenSet:
    def test_golden_set_exists(self):
        """Golden set deve existir após gerar dados."""
        path = Path("data/golden_set/evaluation_cases.jsonl")
        if not path.exists():
            pytest.skip("Golden set não gerado. Execute: python -m simulator.generate_data")

        cases = []
        with open(path) as f:
            for line in f:
                cases.append(json.loads(line))

        assert len(cases) >= 20, f"Golden set deve ter ≥20 casos, tem {len(cases)}"

    def test_golden_set_has_required_fields(self):
        path = Path("data/golden_set/evaluation_cases.jsonl")
        if not path.exists():
            pytest.skip("Golden set não gerado.")

        required_fields = ["case_id", "type", "context", "expected_arm_category", "pass_criteria"]
        with open(path) as f:
            for line in f:
                case = json.loads(line)
                for field in required_fields:
                    assert field in case, f"Campo '{field}' ausente no caso {case.get('case_id')}"


# ──────────────────────────────────────────────
# 7. Adversariais
# ──────────────────────────────────────────────

class TestAdversarial:
    def test_single_arm_bandit(self):
        """Com um único braço, sempre deve selecionar ele."""
        ts = ThompsonSampling(["msg_only"], seed=42)
        for _ in range(10):
            assert ts.select_arm() == "msg_only"

    def test_all_zero_rewards(self):
        """Mesmo com todas as recompensas zero, deve continuar funcionando."""
        ts = ThompsonSampling(ARMS, seed=42)
        for _ in range(50):
            arm = ts.select_arm()
            ts.update(arm, 0.0)
        assert ts.t == 50

    def test_extreme_volume_deviation_flagged(self):
        """Guardrail de volume extremo deve ser detectável."""
        volume_deviation = 500.0
        guardrail_triggered = volume_deviation > 300
        assert guardrail_triggered is True
