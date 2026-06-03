# Relatório de Geração de Dados Sintéticos

## Objetivo

Criar uma camada de experimentação adaptativa sobre o Bank Marketing (Kaggle) que simule o contexto da plataforma NudgeFinance: braços (nudges), eventos de decisão, contexto comportamental e recompensas atrasadas.

---

## Processo de Geração

### Semente aleatória
```python
SEED = 42
rng = np.random.default_rng(SEED)
random.seed(SEED)
```
Todas as amostras aleatórias usam `SEED=42` para reprodutibilidade total.

### 1. offer_catalog (braços)
- **11 braços** definidos manualmente por cluster e estado comportamental
- Categorias: `reflexao_objetivo`, `revisao_risco`, `educacao_financeira`
- Canais: `push`, `in_app`
- Nenhuma mensagem recomenda compra, venda ou manutenção de ativos

### 2. users (usuários sintéticos)
- **500 usuários** gerados com distribuição ponderada por cluster
- Features: frequência de acesso, consultas de ativos, venda pendente, desvio de volume
- Distribuição de clusters:

| Cluster | Peso | Descrição |
|---|---|---|
| conservador_ansioso | 20% | Alta frequência de abertura pós-queda |
| conservador_reativo | 10% | Consultas repetidas pós-volatilidade |
| moderado_hesitante | 25% | Venda iniciada e não concluída |
| agressivo_impulsivo | 20% | Volume acima do padrão |
| super_agressivo_overconfidence | 15% | Operações grandes pós-ganho |
| disengaged | 10% | Baixo engajamento |

### 3. offer_events (impressões)
- **3.000 eventos** gerados ao longo de uma janela temporal simulada (jan/2025)
- Cada evento associa: usuário → braço → contexto → recompensa imediata
- Recompensa imediata = 60% da probabilidade verdadeira (sinal parcial)
- Frequência: 1 evento a cada ~3 minutos com jitter aleatório

### 4. delayed_rewards (recompensas atrasadas)
- 1 registro de recompensa atrasada por evento
- **Janela de atribuição: 12–72 horas**
- `final_reward = 1` se o usuário "retornou à jornada racional" no horizonte
- Probabilidades verdadeiras (`TRUE_REWARD_PROBS`) definidas por (arm_id, cluster)
- Default para pares não mapeados: 0.15

### 5. golden_set (avaliação)
- **20+ casos** cobrindo: típicos, borda, adversariais, por segmento
- Cada caso contém: contexto, categoria esperada, faixa de recompensa, critério pass/fail
- Casos adversariais incluem guardrail de volume extremo (> 300%)

---

## Hipóteses e Limitações

### Hipóteses
1. A probabilidade de recompensa é estacionária dentro da simulação (sem concept drift intencional)
2. A recompensa é binária (0 ou 1) — simplificação do comportamento real
3. O estado emocional é perfeitamente observável pelo cluster — no mundo real, é inferência ruidosa
4. Usuários não interagem entre si (independência)
5. A janela de atribuição de 12–72h é suficiente para capturar o efeito do nudge

### Limitações
1. Dados sintéticos não refletem sazonalidade real (eventos de mercado, crises)
2. A distribuição de clusters é fixada — em produção, pode mudar com o tempo
3. Usuários disengaged têm probabilidade de recompensa muito baixa (0.10–0.12) — podem ser sub-representados na análise de fairness
4. Não há simulação de churn (usuários que abandonam o app)
5. Cold-start não é simulado explicitamente nos eventos — apenas no golden set

### Riscos do Enriquecimento Sintético
1. **Viés de design:** as probabilidades verdadeiras foram definidas pelo desenvolvedor — há risco de otimismo
2. **Ausência de ruído real:** comportamento real tem muito mais variância
3. **Ausência de delayed conversion:** no real, o efeito do nudge pode levar semanas

---

## Reprodutibilidade

```bash
# Recriar todos os dados sintéticos do zero
python -m simulator.generate_data

# Verificar outputs
ls data/synthetic_enrichment/
ls data/golden_set/
```

**Outputs gerados:**
- `data/synthetic_enrichment/offer_catalog.parquet` e `.json`
- `data/synthetic_enrichment/users.parquet`
- `data/synthetic_enrichment/offer_events.parquet`
- `data/synthetic_enrichment/delayed_rewards.parquet`
- `data/synthetic_enrichment/schema.json`
- `data/golden_set/evaluation_cases.jsonl`

---

## Separação dos Dados

```
data/kaggle/          ← Base Kaggle original (não modificada)
data/processed/       ← Base Kaggle tratada (sem duration, tipos corretos)
data/synthetic_enrichment/ ← Camada sintética (fisicamente separada da Kaggle)
data/golden_set/      ← Casos de avaliação offline
```

A separação física garante rastreabilidade e evita contaminação entre base factual e enriquecimento sintético.
