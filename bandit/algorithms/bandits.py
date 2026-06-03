"""
bandit/algorithms/bandits.py

Implementação dos algoritmos Multi-Armed Bandit:
- Baseline determinístico (melhor braço histórico)
- Epsilon-Greedy
- UCB1 (Upper Confidence Bound)
- Thompson Sampling (RECOMENDADO para MVP)

Cada algoritmo herda de BaseBandit e implementa select_arm() e update().
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ──────────────────────────────────────────────
# Estruturas de dados
# ──────────────────────────────────────────────

@dataclass
class ArmStats:
    """Estatísticas de um braço (mensagem)."""
    arm_id: str
    n_pulls: int = 0           # nº de vezes escolhido
    n_rewards: int = 0         # nº de recompensas observadas
    # Para Thompson Sampling: posterior Beta(alpha, beta)
    alpha: float = 1.0         # sucessos + prior
    beta: float = 1.0          # falhas + prior

    @property
    def empirical_mean(self) -> float:
        return self.n_rewards / self.n_pulls if self.n_pulls > 0 else 0.0

    @property
    def posterior_mean(self) -> float:
        """Média da distribuição Beta posterior."""
        return self.alpha / (self.alpha + self.beta)


# ──────────────────────────────────────────────
# Interface base
# ──────────────────────────────────────────────

class BaseBandit(ABC):
    """Interface base para todos os algoritmos MAB."""

    def __init__(self, arm_ids: list[str], seed: int = 42):
        self.arm_ids = arm_ids
        self.rng = np.random.default_rng(seed)
        self.arms: dict[str, ArmStats] = {
            arm_id: ArmStats(arm_id=arm_id) for arm_id in arm_ids
        }
        self.t = 0  # passo de tempo global

    @abstractmethod
    def select_arm(self) -> str:
        """Seleciona o braço a ser puxado."""
        ...

    def update(self, arm_id: str, reward: float) -> None:
        """
        Atualiza as estatísticas do braço com a recompensa observada.
        reward: 0.0 ou 1.0 (binário)
        """
        self.t += 1
        arm = self.arms[arm_id]
        arm.n_pulls += 1
        arm.n_rewards += int(reward)
        self._update_posterior(arm, reward)

    def _update_posterior(self, arm: ArmStats, reward: float) -> None:
        """Hook para atualização de posterior — sobrescrever em Thompson."""
        pass

    def regret(self, true_probs: dict[str, float]) -> float:
        """
        Regret acumulado: diferença entre a recompensa ótima e a obtida.
        """
        best_prob = max(true_probs.values())
        total_reward = sum(
            true_probs.get(arm.arm_id, 0) * arm.n_pulls
            for arm in self.arms.values()
        )
        optimal_reward = best_prob * self.t
        return optimal_reward - total_reward

    def summary(self) -> dict:
        return {
            arm_id: {
                "n_pulls": arm.n_pulls,
                "n_rewards": arm.n_rewards,
                "empirical_mean": round(arm.empirical_mean, 4),
                "posterior_mean": round(arm.posterior_mean, 4),
            }
            for arm_id, arm in self.arms.items()
        }


# ──────────────────────────────────────────────
# 1. Baseline — Política Determinística
# ──────────────────────────────────────────────

class DeterministicBaseline(BaseBandit):
    """
    Baseline: escolhe sempre o braço com maior média empírica histórica.
    Na ausência de dados (cold-start), escolhe aleatoriamente.

    Por que usar como baseline: é equivalente à decisão de um analista
    que sempre usa "o que funcionou antes" — sem exploração.
    """

    def select_arm(self) -> str:
        unpulled = [arm_id for arm_id, arm in self.arms.items() if arm.n_pulls == 0]
        if unpulled:
            return self.rng.choice(unpulled)  # cold-start: exploração aleatória

        return max(self.arms.keys(), key=lambda a: self.arms[a].empirical_mean)


# ──────────────────────────────────────────────
# 2. Epsilon-Greedy
# ──────────────────────────────────────────────

class EpsilonGreedy(BaseBandit):
    """
    Com probabilidade epsilon: explora (braço aleatório).
    Com probabilidade 1-epsilon: explota (melhor braço empírico).

    Por que usar: simples, mas exploração aleatória é ineficiente.
    Bom para didática e comparação.
    """

    def __init__(self, arm_ids: list[str], epsilon: float = 0.1, seed: int = 42):
        super().__init__(arm_ids, seed)
        self.epsilon = epsilon

    def select_arm(self) -> str:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.arm_ids)  # exploração

        # Explotação: melhor média (random tiebreak)
        best_mean = max(arm.empirical_mean for arm in self.arms.values())
        best_arms = [a for a, arm in self.arms.items() if arm.empirical_mean == best_mean]
        return self.rng.choice(best_arms)


# ──────────────────────────────────────────────
# 3. UCB1 — Upper Confidence Bound
# ──────────────────────────────────────────────

class UCB1(BaseBandit):
    """
    Upper Confidence Bound: seleciona o braço com maior UCB score.
    UCB(a) = mean(a) + sqrt(alpha * ln(t) / n_pulls(a))

    Por que usar: exploração guiada por incerteza — braços pouco testados
    recebem um bônus de exploração maior. Mais eficiente que epsilon-greedy.

    Referência: Auer et al. (2002). Finite-time Analysis of the Multiarmed Bandit Problem.
    Nilos-UCB é uma variação contextual desta família (ver docs/architecture-azure.md).
    """

    def __init__(self, arm_ids: list[str], alpha: float = 1.0, seed: int = 42):
        super().__init__(arm_ids, seed)
        self.alpha = alpha  # parâmetro de confiança

    def ucb_score(self, arm: ArmStats) -> float:
        if arm.n_pulls == 0:
            return float("inf")  # garante que braços não testados sejam explorados
        return arm.empirical_mean + math.sqrt(
            self.alpha * math.log(max(self.t, 1)) / arm.n_pulls
        )

    def select_arm(self) -> str:
        scores = {arm_id: self.ucb_score(arm) for arm_id, arm in self.arms.items()}
        return max(scores, key=scores.get)


# ──────────────────────────────────────────────
# 4. Thompson Sampling ⭐ RECOMENDADO PARA MVP
# ──────────────────────────────────────────────

class ThompsonSampling(BaseBandit):
    """
    Thompson Sampling com prior Beta(alpha, beta) para recompensa binária.

    Funcionamento:
    1. Para cada braço, mantém um posterior Beta(alpha, beta)
    2. A cada decisão, amostra theta_a ~ Beta(alpha_a, beta_a) para cada braço
    3. Escolhe o braço com maior amostra
    4. Observa recompensa r e atualiza: alpha += r, beta += (1-r)

    Por que usar no MVP:
    - Exploração bayesiana eficiente: explora mais onde há incerteza
    - Fácil de interpretar: o posterior representa a crença sobre cada braço
    - Lida bem com cold-start: prior Beta(1,1) = distribuição uniforme
    - Suporta delayed rewards: basta atualizar quando a recompensa chegar

    Prior Beta(1, 1): uniforme — nenhuma preferência inicial por braço.
    Pode-se usar priors informativos se houver conhecimento prévio.

    Referência: Russo et al. (2018). A Tutorial on Thompson Sampling.
    """

    def __init__(
        self,
        arm_ids: list[str],
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        seed: int = 42,
    ):
        super().__init__(arm_ids, seed)
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        # Inicializa priors
        for arm in self.arms.values():
            arm.alpha = prior_alpha
            arm.beta = prior_beta

    def _update_posterior(self, arm: ArmStats, reward: float) -> None:
        """Atualiza posterior Beta conjugado."""
        arm.alpha += reward          # sucessos
        arm.beta += (1.0 - reward)   # falhas

    def select_arm(self) -> str:
        """Amostra de cada posterior e escolhe o máximo."""
        samples = {
            arm_id: self.rng.beta(arm.alpha, arm.beta)
            for arm_id, arm in self.arms.items()
        }
        return max(samples, key=samples.get)

    def confidence_interval(self, arm_id: str, ci: float = 0.95) -> tuple[float, float]:
        """Intervalo de credibilidade (HDI) para o posterior de um braço."""
        from scipy.stats import beta as beta_dist
        arm = self.arms[arm_id]
        alpha_ci = (1 - ci) / 2
        lo = beta_dist.ppf(alpha_ci, arm.alpha, arm.beta)
        hi = beta_dist.ppf(1 - alpha_ci, arm.alpha, arm.beta)
        return round(lo, 4), round(hi, 4)


# ──────────────────────────────────────────────
# 5. Bandit por Cluster (wrapper)
# ──────────────────────────────────────────────

class ClusterBandit:
    """
    Mantém uma instância de bandit por cluster de usuário.
    Cada cluster tem seus próprios braços elegíveis e posteriors independentes.

    Isso é um passo intermediário entre o MAB puro e o Contextual Bandit (LinUCB).
    """

    def __init__(
        self,
        cluster_arms: dict[str, list[str]],
        algorithm: str = "thompson",
        seed: int = 42,
        **kwargs,
    ):
        """
        cluster_arms: {cluster_name: [arm_id, arm_id, ...]}
        algorithm: "thompson" | "ucb" | "epsilon_greedy" | "baseline"
        """
        self.algorithm = algorithm
        self.bandits: dict[str, BaseBandit] = {}

        algo_map = {
            "thompson": ThompsonSampling,
            "ucb": UCB1,
            "epsilon_greedy": EpsilonGreedy,
            "baseline": DeterministicBaseline,
        }
        cls = algo_map.get(algorithm, ThompsonSampling)

        for cluster, arms in cluster_arms.items():
            self.bandits[cluster] = cls(arms, seed=seed, **kwargs)

    def select_arm(self, cluster: str) -> str:
        if cluster not in self.bandits:
            raise ValueError(f"Cluster '{cluster}' não encontrado. Disponíveis: {list(self.bandits.keys())}")
        return self.bandits[cluster].select_arm()

    def update(self, cluster: str, arm_id: str, reward: float) -> None:
        self.bandits[cluster].update(arm_id, reward)

    def summary(self) -> dict:
        return {cluster: bandit.summary() for cluster, bandit in self.bandits.items()}
