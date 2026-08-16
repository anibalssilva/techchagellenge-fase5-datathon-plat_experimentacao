# NudgeFinance — Plataforma de Experimentação Adaptativa

**Datathon 7MLET · Pós Tech FIAP · Fase 5**

Uma instituição financeira digital precisa decidir, para cada cliente elegível, **como e quando abordá-lo**. Regras fixas tratam todo mundo igual e envelhecem; testes A/B longos desperdiçam tráfego na variante pior enquanto esperam significância. O NudgeFinance resolve com **Multi-Armed Bandit segmentado**: aloca tráfego proporcionalmente à evidência acumulada, mantém exploração para reagir a mudanças e personaliza a decisão por perfil de cliente.

> **Posicionamento responsável:** a plataforma é apoio à decisão de *comunicação*. Não recomenda comprar, vender ou manter produtos financeiros; decisões sensíveis permanecem com humano no loop.

**No ar:**
| | URL |
|---|---|
| Plataforma de experimentação | https://nudgefinance-app.onrender.com |
| API de decisão | https://nudgefinance-api.onrender.com/docs |
| **Demo no Colab** (nada para instalar) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anibalssilva/techchagellenge-fase5-datathon-plat_experimentacao/blob/main/notebooks/demo_colab.ipynb) |

O notebook do Colab percorre as Etapas 1 a 7 de ponta a ponta — carrega a base real,
mostra a comparação com o baseline, roda o Golden Set, demonstra o guardrail e chama
a API em produção. Roda em cerca de 2 minutos, sem instalar nada localmente.

---

## Etapa 0 — Organização

```
├── README.md                  # documentação consolidada (este arquivo)
├── pyproject.toml             # dependências (+ extra [app] para a interface)
├── requirements.txt           # alternativa ao pyproject
├── data/
│   ├── bank-additional-full.csv    # base Kaggle (CC BY 4.0, versionada)
│   ├── sample_bank_marketing.csv   # amostra sintética p/ smoke-test offline
│   └── kaggle/README.md            # rastreabilidade e dicionário de variáveis
├── src/
│   ├── prepare_data.py        # carga, limpeza, braços, reward
│   ├── segments.py            # segmentação por features reais + fallback
│   ├── features.py            # vetor de contexto (todas as variáveis)
│   ├── bandits.py             # baseline, ε-greedy, UCB1, TS, LinUCB, TS contextual
│   ├── decision.py            # núcleo de decisão (API e interface partilham)
│   └── train.py               # treino multi-seed + MLflow + export
├── api/main.py                # Etapa 5: FastAPI
├── app/streamlit_app.py       # plataforma de experimentação
├── models/policies.json       # posteriors por segmento × política
├── notebooks/                 # Etapa 1: EDA
├── tests/                     # incluindo o Golden Set executável
└── render.yaml                # deploy dos dois serviços
```

### Executar localmente

```bash
git clone https://github.com/anibalssilva/techchagellenge-fase5-datathon-plat_experimentacao.git
cd techchagellenge-fase5-datathon-plat_experimentacao
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app]"

python -m src.train                       # Etapas 3 e 7
pytest tests/ -v                          # inclui o Golden Set
uvicorn api.main:app --reload             # Etapa 5 — http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py        # plataforma
mlflow ui --backend-store-uri sqlite:///mlflow.db   # tracking
```

---

## Etapa 1 — Base Kaggle e EDA

**Base:** [Bank Marketing — henriqueyamahata](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing) · Licença CC BY 4.0 · Origem: UCI ML Repository ([Moro et al., 2014](https://doi.org/10.1016/j.dss.2014.03.001))

- Arquivo: `bank-additional-full.csv` — **41.188 registros** de campanhas de telemarketing de um banco português (2008–2013). Target `y` = assinatura de depósito a prazo.
- **`duration` descartada** por vazamento temporal: a duração da ligação só é conhecida *depois* do contato, então não pode alimentar a decisão. O próprio dataset alerta para isso.
- **Minimização (LGPD):** nenhum identificador, renda, patrimônio, gênero ou raça é utilizado. Base legal = legítimo interesse para otimização de comunicação; finalidade e retenção restritas ao experimento acadêmico.

EDA em [`notebooks/01_eda_baseline_bandit.ipynb`](notebooks/01_eda_baseline_bandit.ipynb). Dicionário completo de variáveis em [`data/kaggle/README.md`](data/kaggle/README.md).

Sem o CSV, o pipeline cai automaticamente em `data/sample_bank_marketing.csv` — amostra sintética **apenas para smoke-test**, sinalizada na saída do treino como `Fonte: sample`. Nenhum número deste README vem dela.

---

## Etapa 2 — Preparação

A base já traz conversão observada, então é usada diretamente — sem geração de dados sintéticos.

| Elemento | Definição |
|---|---|
| **Braços (10)** | canal (`cellular`, `telephone`) × dia (`mon`–`fri`) — variáveis acionáveis pela instituição e registradas no log |
| **Recompensa** | `y` (yes/no) → {1, 0}, direto da base |
| **Contexto** | segmento = faixa etária × `poutcome` × nível de fadiga (`campaign`) |
| **Avaliação** | *offline replay* (Li et al., 2011): a política só observa a recompensa quando escolhe o braço registrado no log |

### Como o contexto entra na decisão

Um bandit não-contextual aprende **um único ranking global** e devolve o mesmo braço para todo cliente. Aqui cada segmento mantém posterior próprio, então perfis distintos recebem abordagens distintas.

As três dimensões vêm de colunas reais:

- **faixa etária** — a relação com conversão é fortemente não-linear nesta base: os extremos (jovens e 60+) respondem acima da faixa central;
- **`poutcome`** — o preditor isolado mais forte do log;
- **fadiga** (de `campaign`) — a conversão cai monotonicamente de **13,0%** no primeiro contato para **4,3%** no oitavo.

Isso produz **24 segmentos** com volume suficiente para posterior próprio. Segmentos rasos colapsam no pai (`poutcome` isolado) e, em último caso, no global — nenhuma decisão se apoia em três observações.

### Shrinkage hierárquico — por que o prior não é Beta(1,1)

Segmentar dilui o log: 24 segmentos × 10 braços = 240 células para ~4.100 eventos casados. Com prior uniforme, o posterior vira ruído e o modelo escolhe mal. Medimos:

| | conversão |
|---|---|
| TS **não**-segmentado | 0,1475 ± 0,0088 |
| TS segmentado, prior Beta(1,1) | **0,1163** ± 0,0041 ← segmentar *piorou* |
| TS segmentado, prior hierárquico | **0,1524** ± 0,0036 ← segmentar passou a ajudar |

A correção: o prior de cada segmento passa a ser o **posterior global**, com força κ = 40 pseudo-observações por braço. Um segmento sem dados decide exatamente como a política global; só quem acumula evidência própria se afasta dela. Foi o que fez a segmentação superar o modelo global em vez de degradá-lo.

---

## Etapa 3 — Baseline e estratégia algorítmica

**Baseline:** a **regra fixa legada** — abordar todo mundo por `telephone|mon`, sem personalização. É o contrafactual honesto do que a instituição fazia antes.

> Um baseline guloso sobre a média empírica (que já observou o log inteiro) seria adversário artificialmente duro: em ambiente estacionário, explotação pura é ótima e a exploração aparece só como custo. Isso mediria o preço da exploração, não o ganho da personalização — que é a pergunta de negócio.

Resultados por offline replay, **5 seeds**, sobre os 41.188 registros reais:

| Política | Família | Variáveis usadas | Conversão média | vs. regra fixa |
|---|---|---|---|---|
| **Thompson Sampling** | segmentada | idade, poutcome, fadiga | **0,1524 ± 0,0036** | **+226,3%** |
| Thompson contextual | contextual | **todas** (30 features) | 0,1445 ± 0,0041 | +209,4% |
| LinUCB | contextual | **todas** (30 features) | 0,1441 ± 0,0070 | +208,6% |
| Epsilon-Greedy (ε=0,1) | global | nenhuma | 0,1290 ± 0,0025 | +176,2% |
| UCB1 (c=1,0) | global | nenhuma | 0,0926 ± 0,0040 | +98,3% |
| Baseline | regra fixa | nenhuma | 0,0467 ± 0,0000 | — |

**O Thompson Sampling segmentado supera a regra fixa em +226,3% relativo** (+10,57 pontos percentuais).

O TS lidera entre as políticas tabulares porque sua exploração *decai sozinha* conforme o posterior concentra, enquanto o ε-greedy mantém 10% de exploração aleatória para sempre — mesmo quando já tem certeza. O UCB1 fica atrás por ser sensível à escala da recompensa em taxas baixas.

### As duas famílias, e por que ambas estão no projeto

**Segmentada** — um posterior Beta por célula (idade × poutcome × fadiga). Interpretável caso a caso: dá para abrir o posterior de um segmento e auditar a decisão. Custo: só usa três variáveis, porque cruzar todas produziria 13.824 células.

**Contextual** (LinUCB, Thompson contextual) — regressão ridge por braço sobre um vetor de **30 features** com todas as variáveis: idade, profissão, estado civil, escolaridade, `poutcome`, `campaign`, `previous`, `pdays`. Não há célula, então combinações nunca observadas são cobertas por generalização — e a profissão passa a agir na decisão. Custo: 300 parâmetros (30 × 10 braços) para ~4.100 eventos casados, e o modelo linear é uma aproximação de uma resposta que não é linear.

As contextuais ficam ~0,008 abaixo da segmentada, cerca de 1–2 desvios. **Empate técnico**, e a explicação é volume de dados, não superioridade conceitual: com este log, a segmentação com shrinkage extrai mais sinal por parâmetro. Com mais tráfego, a expectativa se inverte.

### Por que a avaliação offline favorece quem explora menos

Na varredura de hiperparâmetros das contextuais, o padrão foi monotônico:

| LinUCB | α=0,05 | α=0,2 | α=0,5 | α=1,0 |
|---|---|---|---|---|
| conversão | **0,1512** | 0,1350 | 0,1159 | 0,1050 |

Menos exploração, melhor métrica — sempre. Isso **não é propriedade do algoritmo**: é viés do replay. Explorar significa escolher braços que não coincidem com o log, e a estimativa só usa os eventos coincidentes. A avaliação offline, por construção, cobra o custo da exploração e não credita o benefício dela, que só aparece quando o ambiente muda.

É a mesma razão pela qual um baseline guloso venceria políticas adaptativas num log estacionário. O valor do bandit não está no ponto percentual de um log congelado — está em não congelar a decisão.

### Limitações da avaliação

- O log da base é **observacional, não randomizado**: os braços aparecem com frequências desiguais (`cellular` ~11–14% cada, `telephone` ~7%). O estimador de replay pressupõe log aleatório, então o efeito do braço está **parcialmente confundido** com o perfil de quem o recebeu. O uplift é uma estimativa offline; confirmação exigiria teste online com alocação aleatória.
- O replay descarta eventos sem coincidência de braço (~1/10 do log é aproveitado por política) — é o preço de uma avaliação honesta sem simulador.
- A base reflete um banco português entre 2008 e 2013; taxas absolutas não se transferem a outro mercado. O que se demonstra é o **método**.

---

## Etapa 4 — Golden Set (5 casos)

Implementado como **teste executável** em [`tests/test_golden_set.py`](tests/test_golden_set.py), não apenas como tabela: se uma mudança de modelo quebrar uma expectativa documentada, o CI acusa.

| # | Perfil | Segmento | Recomendação | Faz sentido? |
|---|---|---|---|---|
| 1 | Jovem digital, 26a, sem histórico | `<=30\|nonexistent\|baixa` | celular · terça | Faixa jovem responde melhor ao canal móvel; sem fadiga, aborda-se normalmente |
| 2 | Profissional 34a, `poutcome=success` | `31-45\|success\|baixa` | celular · quinta | Sucesso anterior é o preditor mais forte da base — propensão elevada |
| 3 | Aposentado 71a, primeiro ciclo | `60+\|nonexistent\|baixa` | celular · terça | Faixa 60+ converte acima da média; segmento próprio |
| 4 | **Cliente fatigado, 45a, 9 contatos** | `failure` | **suprimir contato** | **Guardrail: acima do limiar, conversão esperada cai abaixo de metade da taxa global** |
| 5 | Gestora 52a, sucesso anterior | `success` | celular · terça | Fadiga moderada, ainda abaixo do limiar de supressão |

### Guardrail de fadiga — limiar derivado dos dados

O limiar **não é arbitrado**. A conversão cai monotonicamente com o número de contatos, e no **8º contato** passa a ser inferior a metade da taxa global (11,3%):

```
1 contato  → 13,04%      5 contatos →  7,50%
2 contatos → 11,46%      6 contatos →  7,66%
3 contatos → 10,75%      7 contatos →  6,04%
4 contatos →  9,39%      8 contatos →  4,25%  ← limiar
```

E o guardrail **suprime o contato**, em vez de trocar de canal. Trocar seria inócuo: o celular domina o ranking em todos os segmentos, então mascarar o telefone nunca mudaria a escolha — o reason code apareceria sem que nada mudasse. Suprimir é a ação que corresponde ao que "fadiga" significa. Há teste de regressão para isso (`test_guardrail_tem_efeito_real`).

---

## Etapa 5 — Serviço e interface demonstráveis

### API (FastAPI)

```bash
curl -X POST https://nudgefinance-api.onrender.com/recommend \
  -H 'Content-Type: application/json' \
  -d '{"age": 34, "poutcome": "success", "campaign": 2}'
```

| Endpoint | O que faz |
|---|---|
| `POST /recommend` | Recomendação + reason codes, sob uma política escolhida |
| `POST /compare` | Decisão de **todas** as políticas para o mesmo cliente |
| `GET /policy/summary` | Auditoria: métricas, parâmetros e posterior por segmento |
| `GET /segments` | Catálogo de segmentos com volume e conversão |
| `GET /health` | Liveness |

Toda resposta carrega `reason_codes` — o segmento usado, o posterior que decidiu e os guardrails aplicados —, de modo que nenhuma recomendação é uma caixa-preta.

### Plataforma de experimentação (Streamlit)

Três abas: **Decisão e comparação** (perfil + o que cada política decidiria, lado a lado), **Política aprendida** (posterior por braço em cada segmento) e **Desempenho** (comparação com barras de erro entre seeds).

O comparativo é o centro do produto: em **92% dos segmentos** as três políticas adaptativas divergem, o que torna o trade-off exploração × explotação observável em vez de abstrato.

---

## Etapa 6 — Arquitetura-alvo em nuvem (AWS)

Em produção, o serviço de decisão (FastAPI) rodaria em contêiner no **ECS Fargate** atrás de um **Application Load Balancer**, com a imagem versionada no **ECR**. Eventos de impressão e conversões (recompensas atrasadas) chegariam por **Kinesis** e seriam persistidos no **S3** (data lake versionado) e em uma tabela **DynamoDB** que mantém o posterior Beta de cada braço por segmento — permitindo atualização online com baixa latência e leitura consistente pela API. Esse ponto é crítico: o posterior é **estado mutável compartilhado**, e mantê-lo em memória com múltiplas réplicas produziria políticas divergentes por instância, corrompendo o experimento silenciosamente.

O ciclo de MLOps usaria **MLflow em uma instância EC2 pequena** (backend RDS, artefatos em S3) para tracking de cada retreino, **CloudWatch** para observabilidade (conversão por braço, percentual de exploração, alarmes de drift na recompensa e de braço com exposição zero) e **IAM + KMS** para controle de acesso e criptografia. O retreino periódico seria orquestrado por **Step Functions**.

---

## Etapa 7 — Ciclo de vida MLOps

`src/train.py` registra no **MLflow** (backend `sqlite:///mlflow.db`):

- **Parâmetros:** nº de braços e segmentos, priors do TS, força do shrinkage (κ), ε do greedy, constante do UCB, regra do baseline, método de avaliação, dataset e origem, volume mínimo por segmento, coluna descartada por vazamento.
- **Métricas:** conversão média e desvio por política, eventos casados, uplift absoluto e relativo do TS sobre a regra fixa.
- **Artefato:** o `policies.json` de cada execução.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

> A partir do MLflow 3.x o backend de arquivos (`./mlruns`) entrou em modo de manutenção e recusa escrita — daí o uso de sqlite. O registro é *best-effort*: uma falha de tracking não derruba o treino, porque a política é o entregável e o tracking é observabilidade.

**Deploy:** o build em nuvem **não retreina**. O `models/policies.json` é versionado e treinado offline — separação padrão entre treino batch e serving, que também evita esgotar o tempo de build da instância gratuita.

---

## Etapa 8 — Apresentação

Roteiro do pitch (≤5 min): 1️⃣ o problema e por que regra fixa falha (1 min) → 2️⃣ formulação MAB, segmentação e replay sobre dados reais (1 min) → 3️⃣ `python -m src.train` ao vivo, mostrando o adaptativo superando o baseline, e o MLflow (1,5 min) → 4️⃣ demo da plataforma: trocar o perfil e ver a decisão mudar, o comparativo entre políticas e o guardrail suprimindo o contato do cliente fatigado (1,5 min).

---

## Limitações conhecidas

- **Log observacional.** A avaliação offline não substitui teste online; o efeito do braço está parcialmente confundido com o perfil de quem o recebeu.
- **Modelo linear nas políticas contextuais.** LinUCB e TS contextual assumem recompensa linear nas features. A conversão varia de 4% a 65% entre grupos, e a resposta real não é linear — a aproximação é razoável para ordenar braços, não para prever a taxa absoluta. Uma versão logística seria mais correta e é o próximo passo natural.
- **Escolha de variáveis na família segmentada.** A chave usa idade, `poutcome` e fadiga. `job` tem sinal forte e independente da idade (dentro da faixa ≤30, `student` converte 33,2% contra 8,1% de `blue-collar`) e ficou fora da chave para não fragmentar — é justamente o que as políticas contextuais cobrem. `marital` (amplitude 4,8%, que some ao controlar por idade) e `education` (residual 4,8–7,6%, sobreposto a `job`) foram excluídos da chave por sinal fraco, e entram nas contextuais.
- **Recompensa imediata.** A base traz o desfecho da campanha, sem janela de atribuição. Em produção, recompensa atrasada exige reconciliação antes de atualizar o posterior, sob pena de enviesar contra braços de efeito lento.
- **Sem sinais comportamentais de aplicativo.** A visão de produto (inferir ansiedade, aversão à perda, impulsividade a partir de telemetria) exige eventos que esta base não contém — aberturas por hora, venda iniciada e não concluída, desvio de volume. A segmentação atual é um **proxy honesto** construído sobre colunas reais, e a distância entre proxy e visão está declarada aqui em vez de disfarçada com dados sintéticos.
- **Fronteira ética.** Uma plataforma que aprende a influenciar decisão financeira é, tecnicamente, indistinguível de uma que aprende a *explorar* o usuário. O que separa as duas é a **escolha da recompensa**: aqui ela é engajamento com a comunicação, nunca conversão em produto sob estado emocional inferido. Em produção, a taxa de opt-out deve funcionar como **métrica de veto**, não como KPI a otimizar.
