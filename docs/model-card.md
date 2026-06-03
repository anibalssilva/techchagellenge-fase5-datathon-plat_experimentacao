# Model Card — NudgeFinance MAB Policy v1.0.0

> Documento de governança do modelo. Versão: 1.0.0 | Data: 2025-01 | Responsável: Equipe Datathon 7MLET

---

## 1. Identificação do Modelo

| Campo | Valor |
|---|---|
| **Nome** | NudgeFinance MAB Policy |
| **Versão** | v1.0.0 |
| **Tipo** | Multi-Armed Bandit — Thompson Sampling |
| **Linguagem** | Python 3.11 |
| **Framework** | Implementação própria (scipy, numpy) |
| **Repositório** | datathon-7mlet-grupo-XX |

---

## 2. Dados de Treinamento

| Campo | Descrição |
|---|---|
| **Base** | Bank Marketing (Kaggle — henriqueyamahata) |
| **Versão** | 1 (CC BY 4.0) |
| **Tamanho** | ~41.000 registros originais |
| **Enriquecimento** | Camada sintética: 500 usuários, 3.000 eventos, seed=42 |
| **Colunas excluídas** | `duration` (vazamento temporal pós-contato) |
| **Proxy de recompensa** | `y` (assinou depósito a prazo) → engajamento com nudge |
| **Dados sensíveis** | Nenhum dado de identidade, patrimônio, renda, raça ou gênero |

---

## 3. Dados de Avaliação

| Campo | Descrição |
|---|---|
| **Golden set** | 20+ casos versionados em `data/golden_set/evaluation_cases.jsonl` |
| **Tipos de caso** | Típicos, borda, adversariais, por segmento |
| **Avaliação offline** | `bandit/evaluation/offline_eval.py` (reproduzível) |
| **Comparação** | Thompson Sampling vs. Baseline vs. UCB1 vs. Epsilon-Greedy |

---

## 4. Métricas de Performance (Simulação)

| Métrica | Thompson Sampling | Baseline | UCB1 |
|---|---|---|---|
| Recompensa média | ~0.35+ | ~0.20 | ~0.30 |
| Regret acumulado (2000 steps) | Menor | Maior | Intermediário |
| Taxa de braço ótimo | ~60%+ | ~30% | ~50% |

> Valores exatos disponíveis em `reports/bandit_comparison.csv` após execução de `python -m bandit.run_simulation`

---

## 5. Uso Pretendido (Intended Use)

### ✅ Uso adequado
- Selecionar nudges reflexivos/educativos para usuários de app financeiro
- Estimular revisão de objetivo, análise de risco e decisão consciente
- Experimentação adaptativa em ambiente controlado e auditado

### ❌ Fora do escopo (Out-of-Scope Use)
- **Recomendar compra, venda ou manutenção de ativos financeiros**
- Diagnóstico clínico de estados emocionais ou de saúde mental
- Decisões automatizadas sem revisão humana em casos de alto risco
- Uso com dados reais de clientes sem adequação à LGPD
- Deploy em produção real sem aprovação regulatória (CVM, BACEN)

---

## 6. Análise de Fairness

| Dimensão | Status | Observação |
|---|---|---|
| Exposição por cluster | Monitorada | Cada cluster tem política independente |
| Exposição por braço | Verificada no golden set | Nenhum braço com 0 pulls após simulação |
| Viés demográfico | N/A | Dados sintéticos sem atributos protegidos |
| Frequência de nudge | Limitada por guardrail | Cap de frequência evita spam |

**Limitação:** análise de fairness é baseada em dados sintéticos. Em produção real, necessária auditoria por segmento real de usuários.

---

## 7. Vieses Conhecidos

| Viés | Descrição | Mitigação |
|---|---|---|
| **Cold-start** | Novos braços/clusters têm posterior incerto | Prior Beta(1,1) uniforme; exploração inicial |
| **Survivorship bias** | Usuários que desengajam não enviam feedback | Janela de atribuição de recompensa definida |
| **Proxy de recompensa** | "Retorno à jornada racional" é inferido, não observado diretamente | Definição explícita de reward; human-in-the-loop |
| **Base geográfica** | Bank Marketing é dataset europeu (2008-2013) | Camada sintética criada; não usar diretamente para inferências |
| **Viés de confirmação** | MAB pode super-explorar braços que funcionaram no passado | UCB e Thompson têm mecanismo de exploração contínua |

---

## 8. Limitações Técnicas

- O modelo opera em ambiente **simulado** — comportamento em produção pode diferir
- Recompensas atrasadas são **simuladas** com janela de 12–72h; no real, o sinal pode demorar mais
- A inferência de estado emocional (ansiedade, impulsividade) é uma **heurística baseada em eventos**, não um modelo clínico validado
- O classificador de cluster usa regras simples no MVP — em produção, substituir por modelo treinado
- Sem persistência entre sessões do servidor (estado do bandit em memória) — em produção, usar Cosmos DB

---

## 9. Plano de Revisão

| Cadência | Responsável | O que revisar |
|---|---|---|
| A cada 30 dias | ML Engineer | Métricas de recompensa, drift, fairness |
| A cada 90 dias | Produto + Compliance | Pool de mensagens, guardrails, suitability |
| A cada 6 meses | Todos | Model card completo, análise de viés, adequação regulatória |
| Evento crítico | Compliance | Qualquer incidente de uso indevido ou manipulação detectada |
