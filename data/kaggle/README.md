# Dataset Kaggle — Bank Marketing

## Rastreabilidade

| Campo | Valor |
|---|---|
| **Nome** | Bank Marketing |
| **Fonte** | Kaggle — henriqueyamahata |
| **URL** | https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing |
| **Versão usada** | 1 (download em 2025-01) |
| **Licença** | CC BY 4.0 |
| **Origem original** | UCI Machine Learning Repository — Bank Marketing Data Set |
| **Referência acadêmica** | Moro et al. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems |

## Como baixar

```bash
# Via Kaggle CLI (requer KAGGLE_USERNAME e KAGGLE_KEY no .env)
kaggle datasets download -d henriqueyamahata/bank-marketing -p data/kaggle/
unzip data/kaggle/bank-marketing.zip -d data/kaggle/
```

Ou baixe manualmente em: https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing

## Dicionário de variáveis

### Dados do cliente (contexto de decisão)
| Coluna | Tipo | Descrição | Uso |
|---|---|---|---|
| age | int | Idade do cliente | Feature |
| job | str | Tipo de trabalho | Feature |
| marital | str | Estado civil | Feature |
| education | str | Escolaridade | Feature |
| default | str | Inadimplência | Feature |
| housing | str | Empréstimo habitacional | Feature |
| loan | str | Empréstimo pessoal | Feature |

### Dados do contato (contexto de campanha)
| Coluna | Tipo | Descrição | Uso |
|---|---|---|---|
| contact | str | Tipo de contato | Feature |
| month | str | Mês do contato | Feature |
| day_of_week | str | Dia da semana | Feature |
| **duration** | int | **DESCARTADA — vazamento pós-contato** | ❌ Removida |
| campaign | int | Nº de contatos nesta campanha | Feature |
| pdays | int | Dias desde último contato | Feature |
| previous | int | Nº contatos anteriores | Feature |
| poutcome | str | Resultado campanha anterior | Feature |

### Indicadores macroeconômicos
| Coluna | Tipo | Descrição | Uso |
|---|---|---|---|
| emp.var.rate | float | Taxa de variação do emprego | Feature |
| cons.price.idx | float | Índice de preços ao consumidor | Feature |
| cons.conf.idx | float | Índice de confiança do consumidor | Feature |
| euribor3m | float | Taxa Euribor 3 meses | Feature |
| nr.employed | float | Nº de empregados | Feature |

### Target
| Coluna | Tipo | Descrição |
|---|---|---|
| y | str (yes/no) | Cliente assinou depósito a prazo? |

## Decisões de tratamento

### ⚠️ Coluna `duration` — DESCARTADA
**Justificativa:** `duration` representa a duração da ligação de contato, que só é conhecida **após** o contato ser realizado. Usá-la como feature seria vazamento de informação temporal (data leakage), invalidando qualquer avaliação realista do modelo de decisão.

**Referência:** o próprio repositório Kaggle do dataset alerta explicitamente para esse vazamento.

### Coluna `pdays`
Valor 999 indica "nunca foi contatado". Tratado como categoria especial ou imputado como -1.

## Uso neste projeto

Esta base é usada como **proxy de propensão de conversão** — o target `y` (assinou ou não) é análogo à recompensa do nosso MAB (usuário engajou com o nudge?).

Sobre ela, criamos uma **camada sintética** (`data/synthetic_enrichment/`) que simula:
- O catálogo de braços (tipos de mensagem/nudge)
- Eventos de impressão com contexto comportamental
- Recompensas observadas com delay temporal

## Limitações

- Dados de campanha bancária europeia (Portugal, 2008-2013) — não reflete investidores brasileiros
- Não contém dados de comportamento em app (frequência de abertura, consultas de ativos)
- A camada sintética é necessária para simular os eventos comportamentais do nosso contexto
- Não usar para inferências sobre clientes reais
