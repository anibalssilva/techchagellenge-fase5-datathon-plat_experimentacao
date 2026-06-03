# Plano LGPD — NudgeFinance

> Documento de adequação à Lei Geral de Proteção de Dados (Lei nº 13.709/2018)
> Versão: 1.0.0 | Data: 2025-01

---

## 1. Base Legal e Finalidade

| Campo | Valor |
|---|---|
| **Base legal principal** | Legítimo interesse do controlador (art. 7º, IX, LGPD) |
| **Finalidade** | Personalização de comunicações para estimular decisão financeira racional |
| **Controlador (hipotético)** | Instituição financeira digital operadora do app |
| **Operador** | Plataforma NudgeFinance (Datathon — dados sintéticos) |

**Nota:** no projeto acadêmico/Datathon, são usados **exclusivamente dados sintéticos**. Nenhum dado real de titular foi processado.

---

## 2. Minimização de Dados

### Dados coletados (hipotético — produção)
| Dado | Necessário? | Justificativa |
|---|---|---|
| ID de sessão (não-PII) | ✅ Sim | Necessário para rastrear comportamento na sessão |
| Frequência de acesso | ✅ Sim | Feature comportamental central |
| Padrão de consultas | ✅ Sim | Feature comportamental central |
| Perfil de investidor (categoria) | ✅ Sim | Define cluster e braços elegíveis |
| Nome completo | ❌ Não | Não necessário para a decisão de nudge |
| CPF / documento | ❌ Não | Não necessário |
| Patrimônio exato | ❌ Não | Substituído por "desvio de volume vs. perfil" |
| Renda | ❌ Não | Não necessário |
| Raça, gênero, saúde | ❌ Não | Dados sensíveis (art. 11 LGPD) — não coletados |

### Dados NÃO coletados
A plataforma **não coleta nem processa**:
- Dados biométricos
- Dados de saúde ou estado de saúde mental
- Dados de comunicações privadas
- Localização em tempo real
- Histórico de navegação fora do app

---

## 3. Mapeamento de Identificadores

| Identificador | Tipo | Tratamento |
|---|---|---|
| `user_id` | Pseudônimo gerado internamente | Hash one-way; não linkável a CPF sem tabela de mapeamento separada |
| `event_id` | Identificador técnico de evento | Não contém PII |
| `session_id` | Sessão temporária | Expiração automática em 24h |
| Logs de decisão | Contêm `user_id` pseudonimizado | Retenção de 90 dias; acesso restrito |

---

## 4. Ciclo de Retenção

| Tipo de dado | Retenção | Justificativa |
|---|---|---|
| Logs de decisão (auditáveis) | 90 dias | Suficiente para auditoria; minimização |
| Eventos comportamentais brutos | 30 dias | Processados e descartados |
| Features agregadas | 6 meses | Necessário para retreino do modelo |
| Dados de treinamento (sintéticos) | Indefinido | Sem PII; sem risco |
| Posteriors do MAB | Enquanto vigente a política | Resetados a cada nova versão de política |

---

## 5. Política de Logs e Telemetria

```yaml
Logs auditáveis (logs/decisions.jsonl):
  Contém: event_id, user_id (pseudônimo), cluster, arm_id, reason_codes,
          policy_version, timestamp, contexto agregado
  NÃO contém: nome, CPF, patrimônio, histórico de operações reais
  Retenção: 90 dias
  Acesso: restrito a time de compliance e ML Engineering
  Criptografia: em repouso (Azure Blob encryption) e em trânsito (TLS 1.3)

Telemetria de performance (Azure Monitor):
  Contém: latência, taxa de erro, contagem de decisões por cluster
  NÃO contém: user_id ou qualquer identificador
  Retenção: 30 dias
```

---

## 6. Direitos dos Titulares

| Direito (LGPD) | Implementação |
|---|---|
| Acesso aos dados (art. 18, I) | Endpoint `/api/v1/user/{user_id}/data` (a implementar em produção) |
| Retificação (art. 18, III) | Solicitação manual via canal de atendimento |
| Exclusão (art. 18, VI) | Rotina de anonimização/exclusão por `user_id` |
| Portabilidade (art. 18, V) | Export dos dados em formato JSON |
| Revogação de consentimento (art. 18, IX) | Opt-out de nudges no app |
| Explicação de decisão automatizada (art. 20) | `reason_codes` retornados em cada decisão |

---

## 7. Decisões Automatizadas (art. 20 LGPD)

A plataforma toma decisões automatizadas sobre **qual mensagem exibir**. Não toma decisões sobre:
- Concessão de crédito
- Bloqueio de conta
- Recomendação de investimento

**Transparência:** o usuário pode solicitar explicação sobre a mensagem recebida via `reason_codes` expostos na API.

**Human-in-the-loop:** casos com guardrail ativado (volume extremo, frequência severa) são sinalizados para revisão humana antes de qualquer ação adicional.

---

## 8. Plano de Resposta a Incidentes

### Incidente de segurança (vazamento de dados)
```
1. Detecção: Azure Monitor alerta + Log Analytics query
2. Contenção (< 1h): revogar tokens, isolar componente afetado
3. Notificação (< 72h): ANPD notificada conforme art. 48 LGPD
4. Comunicação (< 72h): titulares afetados notificados
5. Remediação: patch + auditoria completa
6. Pós-incidente: relatório técnico + atualização de controls
```

### Incidente de uso indevido da plataforma
```
1. Monitoramento: detectar padrões de reward hacking ou manipulação
2. Kill switch: desativar política afetada imediatamente
3. Investigação: auditar logs de decisão
4. Correção: atualizar guardrails e pool de mensagens
5. Documentação: atualizar System Card e LGPD Plan
```

---

## 9. Transferência Internacional

- **Dados sintéticos** (Datathon): sem transferência internacional de PII
- **Produção (hipotético):** Azure Azure Brasil Sul como região primária; dados não saem do Brasil sem adequação ao art. 33 LGPD

---

## 10. DPO e Responsáveis

| Papel | Responsabilidade |
|---|---|
| DPO (hipotético) | Supervisão geral da adequação LGPD |
| ML Engineer | Minimização de dados, logs, ciclo de retenção |
| Compliance | Revisão periódica, incidentes, direitos dos titulares |
| Produto | Opt-out de nudges, transparência para o usuário |
