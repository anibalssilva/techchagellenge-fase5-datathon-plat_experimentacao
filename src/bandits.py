"""
NudgeFinance — Algoritmos de Multi-Armed Bandit (Datathon 7MLET, Fase 5).

Implementa as referências algorítmicas exigidas no desafio:
  * Baseline determinístico (regra fixa / melhor braço histórico)
  * Epsilon-Greedy
  * UCB1
  * Thompson Sampling (posterior conjugada Beta-Bernoulli)

Todos os algoritmos compartilham a mesma interface:
  select_arm() -> int            escolhe um braço
  update(arm, reward) -> None    atualiza estatísticas com a recompensa observada
  snapshot() -> dict             estado serializável (usado pela API da Etapa 5)
"""

from __future__ import annotations

import numpy as np


class BanditBase:
    """Interface comum a todas as políticas."""

    def __init__(self, n_arms: int, arm_names: list[str] | None = None, seed: int = 42):
        self.n_arms = n_arms
        self.arm_names = arm_names or [f"arm_{i}" for i in range(n_arms)]
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(n_arms, dtype=int)     # nº de vezes que o braço foi puxado
        self.rewards = np.zeros(n_arms, dtype=float)  # soma das recompensas por braço

    def select_arm(self) -> int:  # pragma: no cover - abstrato
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.rewards[arm] += reward

    @property
    def estimated_means(self) -> np.ndarray:
        """Taxa de conversão estimada por braço (0 quando nunca puxado)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            means = np.where(self.counts > 0, self.rewards / self.counts, 0.0)
        return means

    def snapshot(self) -> dict:
        return {
            "policy": type(self).__name__,
            "arm_names": self.arm_names,
            "counts": self.counts.tolist(),
            "rewards": self.rewards.tolist(),
            "estimated_means": self.estimated_means.round(4).tolist(),
        }


class Baseline(BanditBase):
    """Política de controle: oferece SEMPRE o mesmo braço (regra fixa).

    Por padrão usa o braço historicamente mais frequente/melhor, definido na
    construção. Serve como métrica comparativa exigida na Etapa 3.
    """

    def __init__(self, n_arms: int, fixed_arm: int = 0, **kwargs):
        super().__init__(n_arms, **kwargs)
        self.fixed_arm = fixed_arm

    def select_arm(self) -> int:
        return self.fixed_arm


class EpsilonGreedy(BanditBase):
    """Com probabilidade epsilon explora um braço aleatório; caso contrário,
    explota o braço de melhor média estimada."""

    def __init__(self, n_arms: int, epsilon: float = 0.1, **kwargs):
        super().__init__(n_arms, **kwargs)
        self.epsilon = epsilon

    def select_arm(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.estimated_means))


class UCB1(BanditBase):
    """Upper Confidence Bound: otimismo diante da incerteza.

    score(a) = média(a) + c * sqrt(2 ln t / n_a)
    """

    def __init__(self, n_arms: int, c: float = 1.0, **kwargs):
        super().__init__(n_arms, **kwargs)
        self.c = c
        self.t = 0

    def select_arm(self) -> int:
        self.t += 1
        # garante que todo braço seja puxado ao menos uma vez
        untried = np.where(self.counts == 0)[0]
        if len(untried) > 0:
            return int(untried[0])
        bonus = self.c * np.sqrt(2.0 * np.log(self.t) / self.counts)
        return int(np.argmax(self.estimated_means + bonus))


class ThompsonSampling(BanditBase):
    """Exploração bayesiana com posterior conjugada Beta-Bernoulli.

    Priors documentados: Beta(alpha0, beta0) por braço — por padrão Beta(1, 1),
    o prior uniforme (não-informativo). A cada rodada amostra-se
    theta_a ~ Beta(alpha0 + sucessos_a, beta0 + falhas_a) e escolhe-se o braço
    com maior amostra, equilibrando exploração e explotação naturalmente.
    """

    def __init__(self, n_arms: int, alpha0: float = 1.0, beta0: float = 1.0, **kwargs):
        super().__init__(n_arms, **kwargs)
        self.alpha0 = alpha0
        self.beta0 = beta0

    @property
    def alphas(self) -> np.ndarray:
        return self.alpha0 + self.rewards

    @property
    def betas(self) -> np.ndarray:
        return self.beta0 + (self.counts - self.rewards)

    def select_arm(self) -> int:
        samples = self.rng.beta(self.alphas, self.betas)
        return int(np.argmax(samples))

    def snapshot(self) -> dict:
        snap = super().snapshot()
        snap.update({
            "prior": {"alpha0": self.alpha0, "beta0": self.beta0},
            "alphas": self.alphas.tolist(),
            "betas": self.betas.tolist(),
        })
        return snap


def replay_evaluation(policy: BanditBase, logged_arms: np.ndarray,
                      logged_rewards: np.ndarray) -> dict:
    """Avaliação off-policy por *replay* (Li et al., 2011).

    Percorre o log histórico REAL (base Kaggle); quando o braço escolhido pela
    política coincide com o braço registrado no log, a recompensa real (y) é
    "revelada" e usada para atualizar a política. Eventos sem coincidência são
    descartados — o que produz uma estimativa não-viesada da taxa de conversão
    que a política obteria em produção, sem gerar dados sintéticos.
    """
    matched, conversions, curve = 0, 0, []
    for arm_logged, reward in zip(logged_arms, logged_rewards):
        chosen = policy.select_arm()
        if chosen == arm_logged:
            policy.update(chosen, float(reward))
            matched += 1
            conversions += int(reward)
            curve.append(conversions / matched)
    rate = conversions / matched if matched else 0.0
    return {
        "policy": type(policy).__name__,
        "matched_events": matched,
        "conversions": conversions,
        "conversion_rate": round(rate, 4),
        "curve": curve,
    }
