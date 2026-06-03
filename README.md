# 🧠 NudgeFinance — Plataforma de Experimentação Adaptativa

> Datathon 7MLET — Plataforma de nudges comportamentais para decisão financeira racional via Multi-Armed Bandit

---

## Visão do Problema

Investidores tomam decisões financeiras sob influência emocional — ansiedade em quedas, impulsividade em altas, aversão à perda em vendas. Regras fixas e testes A/B longos não se adaptam ao contexto. 

**NudgeFinance** decide, em tempo real, qual mensagem/nudge enviar para cada usuário, aprendendo continuamente qual comunicação promove decisões mais racionais — sem recomendar compra, venda ou manutenção de ativos.

### O que a plataforma FAZ
- Detecta padrões comportamentais que sugerem influência emocional
- Escolhe a melhor mensagem reflexiva/educativa via Multi-Armed Bandit
- Aprende com as respostas observadas (retorno à jornada racional, engajamento)

### O que a plataforma NÃO FAZ
- Não recomenda comprar, vender ou manter ativos
- Não emite diagnóstico emocional sobre o usuário
- Não toma decisões financeiras em nome do usuário

---

## Escopo do Projeto

| Componente | Descrição |
|---|---|
| Base de dados | Bank Marketing (Kaggle) + enriquecimento sintético |
| Algoritmo principal | Thompson Sampling (MVP) + Contextual Bandit (evolução) |
| Baseline | Política determinística (melhor braço histórico por segmento) |
| Referência algorítmica | Nilos-UCB (análise comparativa) |
| Serving | FastAPI com log auditável |
| MLOps | MLflow + ciclo de retreino/aprovação/rollback |
| Cloud alvo | Microsoft Azure |

---

## Estrutura do Repositório

```
datathon-7mlet-grupo-XX/
├── api/                    # FastAPI: endpoint de decisão, contratos, logs
├── ml/                     # Classificador comportamental e features
├── bandit/                 # Algoritmos MAB (Thompson, UCB, Baseline, LinUCB)
├── simulator/              # Simulador de usuários e recompensas
├── data/
│   ├── kaggle/             # Fonte Kaggle + README de rastreabilidade
│   ├── processed/          # Base tratada sem vazamento temporal
│   ├── synthetic_enrichment/ # offer_catalog, offer_events, delayed_rewards
│   └── golden_set/         # evaluation_cases.jsonl (≥20 casos)
├── notebooks/              # EDA, análise algorítmica, fairness
├── config/                 # Parâmetros de política, sementes, ambientes
├── tests/                  # Unit, integração, adversariais
├── docs/                   # architecture-azure.md, model-card, system-card, lgpd-plan
├── dashboards/             # Visualização de experimentos e métricas
├── deploy/                 # Scripts IaC Azure
├── mlops/                  # Retreino, drift, ciclo de vida de políticas
└── reports/                # data-generation.md, relatório técnico
```

---

## Execução Local

### Pré-requisitos
- Python 3.11+
- pip

### Instalação

```bash
git clone https://github.com/seu-grupo/datathon-7mlet-grupo-XX.git
cd datathon-7mlet-grupo-XX

pip install -e ".[dev]"

cp .env.example .env
# edite .env com suas variáveis (sem valores reais de produção)
```

### Comandos principais

```bash
# 1. Gerar dados sintéticos
python -m simulator.generate_data

# 2. Rodar simulação MAB (Thompson vs Baseline)
python -m bandit.run_simulation

# 3. Avaliação offline com golden set
python -m bandit.evaluation.offline_eval

# 4. Subir API de decisão local
uvicorn api.main:app --reload --port 8000

# 5. Rodar todos os testes
pytest tests/ -v

# 6. Rastrear experimentos (MLflow UI)
mlflow ui --port 5000
```

### Exemplo de chamada à API

```bash
curl -X POST http://localhost:8000/api/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "usr_001",
    "cluster": "conservador_ansioso",
    "behavioral_state": "anxiety",
    "session_opens_last_hour": 8,
    "asset_queries_last_30min": 4,
    "pending_sale_minutes": 0
  }'
```

**Resposta esperada:**
```json
{
  "arm_id": "msg_horizonte_longo",
  "message": "Oscilações de curto prazo fazem parte. Vale lembrar qual era seu objetivo ao investir neste ativo?",
  "reason_codes": ["high_session_frequency", "cluster_conservador_ansioso"],
  "policy_version": "v1.2.0",
  "experiment_id": "exp_thompson_001",
  "timestamp": "2025-01-15T14:30:00Z"
}
```

---

## Limitações Conhecidas

- O projeto usa **dados sintéticos** baseados em Bank Marketing (Kaggle) — não reflete comportamento real de investidores
- A inferência de estado emocional é uma **heurística probabilística**, não um diagnóstico clínico
- O modelo não foi validado em ambiente regulado real
- Recompensas atrasadas são simuladas com janela de 24–72h
- A arquitetura Azure é um **plano de deploy**, não uma implementação em produção

---

## Documentação

| Documento | Localização |
|---|---|
| Arquitetura Azure | `docs/architecture-azure.md` |
| Model Card | `docs/model-card.md` |
| System Card | `docs/system-card.md` |
| Plano LGPD | `docs/lgpd-plan.md` |
| Geração de dados | `reports/data-generation.md` |
| Relatório técnico | `reports/technical-report.md` |

---

## Referências

- [Bank Marketing Dataset — Kaggle (henriqueyamahata)](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing)
- Datathon 7MLET — Material do desafio (POS TECH)
- Russo et al. (2018). *A Tutorial on Thompson Sampling*
- Li et al. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation* (LinUCB)
- Auer et al. (2002). *Finite-time Analysis of the Multiarmed Bandit Problem* (UCB)
