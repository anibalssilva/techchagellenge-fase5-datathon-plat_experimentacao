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

    Os priors aceitam escalar (Beta(1,1) uniforme, o padrão documentado) ou
    vetor por braço. A forma vetorial habilita *shrinkage hierárquico*: um
    segmento recebe como prior o posterior global, de modo que segmentos com
    poucos dados decidem como a política global e apenas segmentos com
    evidência própria suficiente se afastam dela. Sem isso, segmentar dilui o
    log em células rasas e o posterior passa a ser ruído.
    """

    def __init__(self, n_arms: int, alpha0: float | np.ndarray = 1.0,
                 beta0: float | np.ndarray = 1.0, **kwargs):
        super().__init__(n_arms, **kwargs)
        self.alpha0 = np.broadcast_to(np.asarray(alpha0, dtype=float), (n_arms,)).copy()
        self.beta0 = np.broadcast_to(np.asarray(beta0, dtype=float), (n_arms,)).copy()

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
            "prior": {
                "alpha0": self.alpha0.round(4).tolist(),
                "beta0": self.beta0.round(4).tolist(),
            },
            "alphas": self.alphas.round(4).tolist(),
            "betas": self.betas.round(4).tolist(),
        })
        return snap


class SegmentedBandit:
    """Mantém uma política independente por segmento de cliente.

    É a camada que faz o contexto entrar na decisão: o braço escolhido para um
    cliente depende do segmento a que ele pertence, e não de um ranking único
    global. Cada segmento acumula seu próprio posterior a partir apenas dos
    eventos daquele segmento.

    Passo intermediário, deliberado, entre o MAB puro e o bandit contextual
    (LinUCB / TS contextual): mantém a interpretabilidade do posterior Beta por
    braço — auditável caso a caso — sem exigir o volume de dados que um modelo
    contextual precisa para não sobreajustar.
    """

    def __init__(self, segments: list[str], n_arms: int, policy_cls,
                 arm_names: list[str] | None = None, seed: int = 42, **kwargs):
        self.segments = list(segments)
        self.n_arms = n_arms
        self.policy_name = policy_cls.__name__
        # Seed distinto por segmento evita que todos explorem em sincronia,
        # o que criaria correlação espúria entre segmentos.
        self.policies = {
            seg: policy_cls(n_arms, arm_names=arm_names, seed=seed + i, **kwargs)
            for i, seg in enumerate(self.segments)
        }

    def select_arm(self, segment: str) -> int:
        return self.policies[segment].select_arm()

    def update(self, segment: str, arm: int, reward: float) -> None:
        self.policies[segment].update(arm, reward)

    def snapshot(self) -> dict:
        return {
            "policy": self.policy_name,
            "segments": {seg: p.snapshot() for seg, p in self.policies.items()},
        }


def replay_evaluation_segmented(bandit: SegmentedBandit, segments: np.ndarray,
                                logged_arms: np.ndarray,
                                logged_rewards: np.ndarray) -> dict:
    """Replay off-policy (Li et al., 2011) com decisão por segmento.

    Mesma mecânica do replay não-segmentado — a política só observa a
    recompensa quando escolhe o braço registrado no log —, mas a escolha
    consulta a política do segmento do evento. O estimador permanece
    não-viesado porque o log da base Kaggle não foi gerado pela política em
    avaliação.
    """
    matched = conversions = 0
    por_segmento: dict[str, dict] = {}

    for seg, arm_logged, reward in zip(segments, logged_arms, logged_rewards):
        chosen = bandit.select_arm(seg)
        if chosen != arm_logged:
            continue
        bandit.update(seg, chosen, float(reward))
        matched += 1
        conversions += int(reward)
        d = por_segmento.setdefault(seg, {"matched": 0, "conversions": 0})
        d["matched"] += 1
        d["conversions"] += int(reward)

    for d in por_segmento.values():
        d["conversion_rate"] = round(d["conversions"] / d["matched"], 4)

    return {
        "policy": bandit.policy_name,
        "matched_events": matched,
        "conversions": conversions,
        "conversion_rate": round(conversions / matched, 4) if matched else 0.0,
        "by_segment": por_segmento,
    }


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
