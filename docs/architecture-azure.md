# Arquitetura-Alvo Azure — NudgeFinance

## Diagrama de Arquitetura

```mermaid
graph TB
    subgraph Cliente["📱 Canal Digital (App)"]
        APP[App Mobile / Web]
        SDK[Event SDK]
    end

    subgraph Ingestion["📥 Ingestão de Eventos"]
        EH[Azure Event Hubs\nStreaming de eventos]
        SF[Azure Stream Analytics\nProcessamento em tempo real]
    end

    subgraph Storage["🗄️ Armazenamento"]
        ADLS[Azure Data Lake Storage Gen2\nDados brutos e processados]
        COSMOS[Azure Cosmos DB\nEstado de sessão\nbaixa latência]
        BLOB[Azure Blob Storage\nModelos, artefatos, logs]
    end

    subgraph ML["🤖 Machine Learning"]
        AML[Azure Machine Learning\nFeature Store + Registro]
        FS[Feature Store\nFeatures comportamentais versionadas]
        BANDIT[Motor MAB\nThompson Sampling + UCB]
        MLFLOW[MLflow no Azure ML\nTracking de experimentos]
    end

    subgraph Serving["⚡ Serving"]
        ACA[Azure Container Apps\nAPI de Decisão FastAPI]
        APIM[Azure API Management\nGateway + Rate limiting]
    end

    subgraph AI["🧠 IA e RAG"]
        AOAI[Azure OpenAI\nAssistente LLM]
        AISEARCH[Azure AI Search\nRAG - políticas internas sintéticas]
    end

    subgraph Observability["📊 Observabilidade"]
        MON[Azure Monitor\n+ Application Insights]
        LA[Log Analytics Workspace\nLogs auditáveis de decisão]
        DASH[Azure Managed Grafana\nDashboard de experimentos]
    end

    subgraph Governance["🔒 Governança e Segurança"]
        KV[Azure Key Vault\nSegredos e credenciais]
        MI[Managed Identity\nAutenticação sem senha]
        POLICY[Azure Policy\nCompliance e guardrails]
        PURVIEW[Microsoft Purview\nCatálogo de dados e lineage]
    end

    subgraph MLOps["🔄 MLOps"]
        AML_PIPE[Azure ML Pipelines\nRetreino automatizado]
        APPROVAL[Approval Gate\nHuman-in-the-loop]
        ACR[Azure Container Registry\nImagens versionadas]
    end

    %% Fluxo principal
    APP -->|eventos comportamentais| SDK
    SDK -->|streaming| EH
    EH --> SF
    SF -->|eventos processados| COSMOS
    SF -->|histórico| ADLS

    COSMOS -->|contexto de sessão| ACA
    ADLS -->|dados de treino| AML
    AML --> FS
    FS -->|features em tempo real| ACA
    ACA --> BANDIT
    BANDIT -->|braço selecionado| ACA
    ACA -->|decisão + reason codes| APIM
    APIM -->|nudge| APP

    %% Feedback loop
    APP -->|recompensa observada| ACA
    ACA -->|update posterior| BANDIT

    %% Assistente LLM/RAG
    ACA -->|consulta| AOAI
    AOAI --> AISEARCH
    AISEARCH -->|políticas sintéticas| AOAI

    %% Observabilidade
    ACA -->|logs auditáveis| LA
    ACA -->|métricas| MON
    MON --> DASH
    LA --> DASH

    %% Segurança
    KV -->|segredos| ACA
    MI --> ACA
    MI --> AML
    POLICY --> ACA

    %% MLOps
    AML --> MLFLOW
    MLFLOW --> AML_PIPE
    AML_PIPE --> APPROVAL
    APPROVAL -->|política aprovada| ACR
    ACR -->|deploy| ACA

    %% Governança
    ADLS --> PURVIEW
    AML --> PURVIEW
```

## Mapeamento de Serviços Azure

| Camada | Serviço Azure | Função | Justificativa |
|---|---|---|---|
| **Compute / API** | Azure Container Apps | Servir a Decision API (FastAPI) | Serverless, escala a zero, gerenciado, ideal para APIs event-driven |
| **API Gateway** | Azure API Management | Rate limiting, autenticação, monitoramento | Centraliza acesso, evita abuso, facilita versionamento |
| **Streaming** | Azure Event Hubs | Ingestão de eventos comportamentais | Alta vazão, integração nativa com Stream Analytics e AML |
| **Processamento RT** | Azure Stream Analytics | Agregação de features em tempo real | SQL-like, zero infra, integra com Event Hubs e ADLS |
| **Data Lake** | ADLS Gen2 | Armazenamento de dados brutos e processados | Hierárquico, custo baixo, integra com AML e Synapse |
| **Estado de sessão** | Azure Cosmos DB | Contexto de baixa latência por usuário | < 10ms P99, multi-região, ideal para serving |
| **Artefatos** | Azure Blob Storage | Modelos, logs, golden set | Simples, barato, integra com AML |
| **ML Platform** | Azure Machine Learning | Feature store, treino, registro, deploy | Plataforma unificada, MLflow nativo, pipelines |
| **Experimentos** | MLflow no Azure ML | Tracking de políticas e métricas | Padrão da indústria, integração nativa com AML |
| **IA / RAG** | Azure OpenAI | Assistente LLM para explicar experimentos | Custo controlado, dados na Azure, compliance |
| **Search / RAG** | Azure AI Search | Recuperar políticas internas sintéticas | Vetorial + léxico, integra com AOAI |
| **Observabilidade** | Azure Monitor + App Insights | Métricas, traces, alertas | Integração nativa com todos os serviços |
| **Logs** | Log Analytics Workspace | Logs auditáveis de decisão imutáveis | Retenção configurável, queries KQL |
| **Dashboard** | Azure Managed Grafana | Visualização de experimentos e regret | Dashboards em tempo real, integra com Monitor |
| **Segredos** | Azure Key Vault | API keys, connection strings | Nenhum segredo no código; rotação automática |
| **Identidade** | Managed Identity | Autenticação sem senha entre serviços | Zero credenciais fixas, melhor prática de segurança |
| **Compliance** | Azure Policy | Guardrails de configuração | Enforça padrões de segurança automaticamente |
| **Lineage** | Microsoft Purview | Catálogo e linhagem de dados | Rastreabilidade de dados para auditoria e LGPD |
| **CI/CD** | Azure ML Pipelines + ACR | Retreino, versionamento, deploy | Pipeline completo de MLOps com approval gate |

## Fluxo de Dados Detalhado

### Decisão em tempo real (P99 < 200ms)
```
1. Usuário abre app → evento capturado pelo SDK
2. SDK publica no Event Hubs (< 10ms)
3. Container Apps recebe request de decisão diretamente via API
4. Cosmos DB fornece contexto de sessão (< 10ms)
5. Feature Store fornece features pré-calculadas (< 20ms)
6. Motor MAB (Thompson Sampling) seleciona braço (< 5ms)
7. Guardrails verificados (< 5ms)
8. Decisão retornada com reason codes (< 50ms total)
9. Log auditável escrito no Log Analytics (async)
```

### Feedback e atualização (delayed rewards)
```
1. Usuário "retorna à jornada racional" (recompensa observada)
2. App envia POST /api/v1/feedback com reward e delay_hours
3. Container Apps atualiza posterior do MAB (Bayesian update)
4. Atualização logada no Log Analytics
5. Novo estado do posterior persiste em memória / Cosmos DB
```

### MLOps — promoção de nova política
```
1. Analista propõe nova hipótese (novo pool de mensagens)
2. AML Pipeline executa treino/simulação com nova política
3. Métricas calculadas vs. baseline: regret, conversão, fairness
4. Approval Gate: revisor humano aprova ou rejeita
5. Se aprovado: imagem buildada no ACR, deploy no Container Apps
6. Monitoramento de drift ativado para a nova política
7. Rollback automático se métricas degradam > threshold
```

## Plano de Segredos e Credenciais

```yaml
# Nunca hardcoded no código ou repositório
Secrets:
  - Azure OpenAI API Key → Key Vault secret: "aoai-api-key"
  - Cosmos DB connection string → Key Vault secret: "cosmos-conn"
  - MLflow tracking URI → Key Vault secret: "mlflow-uri"
  - Storage account key → substituído por Managed Identity

Managed Identity:
  - Container Apps → acessa Key Vault, Cosmos DB, ADLS, ACR
  - Azure ML → acessa ADLS, ACR, Key Vault
  - Stream Analytics → acessa Event Hubs, ADLS

Autenticação:
  - Workload Identity para CI/CD
  - Nenhuma service principal com senha fixa
```

## Estimativa Qualitativa de Custo (Azure)

| Serviço | Tier sugerido (MVP) | Observação |
|---|---|---|
| Container Apps | Consumption plan | Escala a zero fora de carga |
| Event Hubs | Basic (1 TU) | Suficiente para piloto |
| Cosmos DB | Serverless | Custo por request; ideal para MVP |
| ADLS Gen2 | LRS | Redundância local suficiente para dados sintéticos |
| Azure ML | Basic workspace | Feature store e tracking |
| Azure OpenAI | Pay-per-token | Volume baixo no MVP |
| Log Analytics | Pay-per-GB (primeiros 5GB grátis) | |

**TCO estimado (MVP, tráfego baixo):** < USD 200/mês

## Trade-offs e Alternativas Descartadas

| Alternativa | Por que descartada |
|---|---|
| AWS/GCP | Datathon especifica exclusivamente Azure |
| Kubernetes (AKS) | Complexidade desnecessária para MVP; Container Apps é suficiente |
| Redis para estado | Cosmos DB cobre o caso com menor overhead operacional |
| Kafka | Event Hubs é compatível com protocolo Kafka e gerenciado |
| Armazenamento de modelos no repositório | Proibido pelo .gitignore; modelos grandes vão para ADLS/ACR |

## Cenários de Escala

| Cenário | Ajuste |
|---|---|
| 10x mais usuários | Scale-out automático do Container Apps; Event Hubs: aumentar TUs |
| Redução de volume | Container Apps escala a zero (consumption plan) |
| Novo cluster de usuário | Adicionar cluster no ClusterBandit; sem mudança de infra |
| Nova política MAB | Pipeline MLOps + approval gate; zero downtime via slot swap |
