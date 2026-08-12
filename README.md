# NudgeFinance — Plataforma de Experimentação Adaptativa

**Datathon 7MLET · Pós Tech FIAP · Fase 5**

Uma instituição financeira digital precisa decidir, para cada cliente elegível, **como e quando abordá-lo** (canal de contato × dia da semana). Regras fixas e testes A/B longos desperdiçam tráfego e demoram a reagir a mudanças de contexto. O NudgeFinance resolve isso com **Multi-Armed Bandits**: identifica comportamentos distintos, equilibra exploração e explotação e aprende com as respostas reais observadas — sem congelar a decisão em regras estáticas.

> **Posicionamento responsável:** a plataforma é apoio à decisão de *comunicação*. Não recomenda comprar/vender/manter produtos financeiros; decisões sensíveis permanecem com humano no loop.

---

## Base de dados (Etapa 1)

**Kaggle:** [Bank Marketing — henriqueyamahata](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing) · Licença CC BY 4.0

- Arquivo utilizado: `bank-additional-full.csv` (41.188 registros, campanhas de telemarketing de um banco português; target `y` = assinatura de depósito a prazo).
- **Coluna `duration` descartada** por vazamento temporal: a duração da ligação só é conhecida após o contato.
- **Minimização (LGPD):** nenhum identificador, renda, gênero ou raça é utilizado; base legal = legítimo interesse para otimização de comunicação, finalidade e retenção restritas ao experimento.

Baixe o CSV do Kaggle e salve em `data/bank-additional-full.csv`. Sem ele, o pipeline usa automaticamente `data/sample_bank_marketing.csv` — uma amostra sintética de demonstração (apenas para smoke-test, não para conclusões).

## Formulação (Etapa 2)

| Elemento | Definição |
|---|---|
| **Braços (10)** | canal (`cellular`, `telephone`) × dia (`mon`–`fri`) — variáveis acionáveis registradas no log |
| **Recompensa** | `y` (yes/no) → conversão real {1, 0}, direto da base Kaggle |
| **Avaliação** | *Offline replay* (Li et al., 2011): a política só observa a recompensa quando escolhe o braço registrado no log — estimativa não-viesada, **sem dados sintéticos** |

## Algoritmos e resultados (Etapa 3)

| Política | Papel | Conversão média (5 seeds) |
|---|---|---|
| **Baseline determinístico** | Regra fixa legada: sempre `telephone\|mon` | ~5,4% |
| Epsilon-Greedy (ε=0,1) | Exploração permanente de 10% do tráfego | ~14,2% |
| UCB1 (c=1,0) | Otimismo diante da incerteza | ~11,5% |
| **Thompson Sampling** | Exploração bayesiana, posterior **Beta-Bernoulli** com prior uniforme Beta(1,1) documentado | ~13,7% |

**Uplift Thompson vs Baseline: superior a +150% relativo.** A curva de aprendizado no notebook mostra o TS concentrando tráfego nos braços `cellular|*` de maior conversão, com exploração decrescente conforme o posterior concentra — enquanto o ε-greedy mantém exploração fixa (trade-off analisado no notebook). *(Valores da amostra de demonstração; com a base Kaggle completa o padrão se mantém: `telephone` converte ~5% vs ~15% dos melhores braços `cellular`.)*

## Golden Set — 5 casos de teste (Etapa 4)

O notebook gera a tabela com 5 perfis (jovem digital, profissional com `poutcome=success`, aposentado, cliente fatigado com 8 contatos, gestora) e a recomendação de cada um, com justificativa. Destaque: o **cliente fatigado aciona o guardrail** e fica restrito ao canal menos intrusivo — personalização responsável verificável.

## Como executar (Etapa 0 / Etapa 5)

```bash
git clone <este-repo> && cd <este-repo>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# (opcional, recomendado) coloque bank-additional-full.csv em data/

# Etapas 3 + 7: comparação de políticas + registro no MLflow
python -m src.train
mlflow ui        # http://127.0.0.1:5000

# Notebook (Etapas 1–4): notebooks/01_eda_baseline_bandit.ipynb
jupyter notebook notebooks/01_eda_baseline_bandit.ipynb

# Etapa 5: API de decisão
uvicorn api.main:app --reload
curl -X POST http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"age": 34, "job": "technician", "poutcome": "success", "campaign": 2}'
```

Endpoints: `POST /recommend` (recomendação + reason codes), `GET /policy/summary` (auditoria da política), `GET /health`.

## Arquitetura-alvo em nuvem — AWS (Etapa 6)

Em produção, o serviço de decisão (FastAPI) rodaria em um contêiner no **Amazon ECS Fargate** atrás de um **Application Load Balancer**, com a imagem versionada no **ECR**. Os eventos de impressão e as conversões (recompensas atrasadas) chegariam via **Amazon Kinesis** e seriam persistidos no **S3** (data lake, com versionamento de dados) e em uma tabela **DynamoDB** que mantém o posterior Beta de cada braço — permitindo atualização online da política com latência baixa e leitura consistente pela API.

O ciclo de MLOps usaria **MLflow em uma instância EC2 pequena (backend S3/RDS)** para tracking de parâmetros e métricas de cada retreino, **CloudWatch** para observabilidade (taxa de conversão por braço, percentual de exploração, alarmes de drift na recompensa) e **IAM + KMS** para controle de acesso e criptografia, atendendo aos requisitos de governança e LGPD. O retreino/replay periódico seria orquestrado por um job agendado no **AWS Step Functions**.

## Ciclo de vida MLOps (Etapa 7)

`src/train.py` registra no **MLflow local** (`./mlruns`): parâmetros (nº de braços, priors do TS, ε, constante do UCB, regra do baseline, método de avaliação, dataset) e métricas (conversão média ± desvio por política em 5 seeds, uplift TS vs baseline). A última célula do notebook lista as runs registradas.

## Estrutura do repositório

```
├── README.md                  # documentação consolidada (este arquivo)
├── requirements.txt
├── data/                      # bank-additional-full.csv (Kaggle) + amostra de demo
├── notebooks/
│   └── 01_eda_baseline_bandit.ipynb   # Etapas 1–4 (+ verificação MLflow)
├── src/
│   ├── prepare_data.py        # carga, limpeza, braços, reward
│   ├── bandits.py             # Baseline, ε-Greedy, UCB1, Thompson Sampling, replay
│   └── train.py               # comparação multi-seed + MLflow + export da política
├── api/
│   └── main.py                # Etapa 5: FastAPI com guardrails e reason codes
└── models/
    └── policy.json            # posterior TS treinado (consumido pela API)
```

## Apresentação (Etapa 8)

Roteiro do vídeo pitch (≤5 min): 1️⃣ problema de negócio e por que regras fixas falham (1 min) → 2️⃣ formulação MAB e replay sobre dados reais (1 min) → 3️⃣ `python -m src.train` ao vivo mostrando o adaptativo superando o baseline + MLflow UI (1,5 min) → 4️⃣ demo da API com um caso do Golden Set, incluindo o guardrail de fadiga (1,5 min).

## Limitações conhecidas

- O replay descarta eventos sem coincidência de braço (~1/10 do log é aproveitado por política); é o preço de uma avaliação honesta sem simulador.
- Os braços atuais não usam contexto do cliente na *escolha* (bandit não-contextual); o guardrail de fadiga é a primeira camada contextual. Evolução natural: LinUCB/TS contextual com `age_band`, `job` e `poutcome`.
- A base reflete campanhas de 2008–2013 de um banco português; taxas absolutas não se transferem a outro mercado — o que se demonstra é o *método*.
