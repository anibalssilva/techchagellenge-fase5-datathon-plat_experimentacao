# System Card — NudgeFinance Platform v1.0.0

> Documento de governança do sistema completo. Versão: 1.0.0 | Data: 2025-01

---

## 1. Escopo do Sistema

**NudgeFinance** é uma plataforma de experimentação adaptativa que decide, em tempo real, qual nudge reflexivo/educativo enviar para usuários de um app financeiro, utilizando Multi-Armed Bandit (Thompson Sampling).

### O que o sistema faz
- Detecta padrões comportamentais que podem indicar influência emocional na decisão financeira
- Seleciona a mensagem mais adequada via MAB (aprendizado contínuo)
- Registra log auditável de cada decisão
- Aprende com feedbacks de recompensa (imediatos e atrasados)

### O que o sistema NÃO faz
- Não recomenda compra, venda ou manutenção de ativos
- Não emite diagnóstico clínico
- Não toma decisões financeiras em nome do usuário
- Não opera em produção real regulada (projeto acadêmico)

---

## 2. Fluxo de Decisão

```
Evento do usuário (abertura, consulta, venda pendente)
   ↓
Feature extraction (frequência, recência, desvio de volume)
   ↓
Classificação de cluster (regras + perfil de investidor)
   ↓
Guardrails (volume extremo? frequência severa? → human review flag)
   ↓
Thompson Sampling → seleção do braço (mensagem)
   ↓
Log auditável (event_id, arm_id, reason_codes, policy_version)
   ↓
Entrega do nudge ao usuário
   ↓
Recompensa observada (imediata ou delayed) → update posterior
```

---

## 3. Dependências

| Dependência | Versão | Criticidade | Fallback |
|---|---|---|---|
| FastAPI | ≥0.111 | Alta | Container restart |
| scipy (Thompson Sampling) | ≥1.13 | Alta | Fallback para baseline |
| MLflow | ≥2.13 | Média | Log local em JSONL |
| Azure Container Apps | Managed | Alta | Rollback para versão anterior |
| Cosmos DB | Managed | Alta | Cache local em memória |
| Event Hubs | Managed | Média | Processamento síncrono via API |

---

## 4. Guardrails

| Guardrail | Condição | Ação |
|---|---|---|
| **Volume extremo** | `volume_deviation_pct > 300` | Flag para revisão humana; logar `guardrail_triggered=True` |
| **Frequência severa** | `session_opens_last_hour > 20` | Mesma ação + reduzir frequência de nudge |
| **Cap de frequência** | > 3 nudges por usuário por dia | Suprimir envio |
| **Mensagem de recomendação** | Qualquer arm que contenha "compre", "venda", "manter" | Bloqueio no pipeline de mensagens (validação do catálogo) |
| **Cluster desconhecido** | Cluster não mapeado | Retornar erro 422; não enviar nudge |
| **Suitability** | Operação fora do perfil de investidor | Adicionar reason_code; não bloquear, mas sinalizar |

---

## 5. Cenários de Risco

### Reward Hacking
**Risco:** o MAB aprende a maximizar cliques em vez de decisão racional.
**Mitigação:** definir reward como "retorno à jornada racional" (não cancelou operação impulsiva), não como "clicou na mensagem". Monitorar correlação entre reward e operações fora do perfil.

### Manipulação do Contexto
**Risco:** usuário ou sistema malicioso envia contexto falso para obter mensagem específica.
**Mitigação:** API autenticada via APIM; contexto validado pelo Pydantic schema; log auditável de todos os inputs.

### Abuso do Assistente LLM
**Risco:** usuário usa o assistente RAG para extrair políticas internas ou contornar guardrails.
**Mitigação:** sistema prompt restritivo; apenas políticas sintéticas no índice; sem acesso a dados reais de clientes.

### Violação de Suitability
**Risco:** nudge inadequado para o perfil de investidor (ex.: mensagem de risco para conservador).
**Mitigação:** braços elegíveis filtrados por cluster; pool de mensagens curado por perfil; revisão humana periódica.

### Inferência Incorreta de Estado Emocional
**Risco:** classificar erroneamente o estado do usuário e enviar mensagem inadequada.
**Mitigação:** estados são heurísticos probabilísticos, não diagnósticos; cap de frequência; mensagens sempre reflexivas (nunca prescritivas).

### Drift de Comportamento
**Risco:** padrões comportamentais mudam com o tempo e o modelo fica desatualizado.
**Mitigação:** monitoramento de drift em Azure Monitor; retreino periódico com approval gate; rollback automático.

---

## 6. Plano de Monitoramento

| Métrica | Frequência | Alerta em | Responsável |
|---|---|---|---|
| Recompensa média por cluster | Diária | Queda > 20% | ML Engineer |
| Regret acumulado | Semanal | Aumento anômalo | ML Engineer |
| Fairness de exposição | Semanal | Cluster com < 5% das impressões | ML + Produto |
| Taxa de guardrail ativado | Diária | > 5% das decisões | Compliance |
| Latência P99 da API | Tempo real | > 500ms | DevOps |
| Taxa de erro da API | Tempo real | > 1% | DevOps |
| Drift de features | Semanal | PSI > 0.2 | ML Engineer |

---

## 7. Ciclo de Vida de Políticas

```
Hipótese → Simulação offline → Avaliação no golden set
→ Approval gate (revisor humano) → Deploy canário (10% tráfego)
→ Monitoramento (48h) → Promoção total OU rollback
```

**Rollback:** automático se recompensa média cair > 20% em 24h ou se taxa de guardrail subir > 10%.

---

## 8. Limitações Conhecidas

- Estado do MAB em memória (MVP): reinicia com novo deploy
- Sem persistência cross-session do usuário no MVP
- Recompensa observada é proxy, não medida direta de decisão racional
- Análise de fairness baseada em dados sintéticos
- Não validado em ambiente regulado real (CVM, BACEN)

---

## 9. Revisão Periódica

| Cadência | Responsável | Escopo |
|---|---|---|
| 30 dias | ML Engineer | Métricas, drift, guardrails |
| 90 dias | Produto + Compliance | Pool de mensagens, suitability |
| 6 meses | Todos | System card, model card, LGPD plan |
