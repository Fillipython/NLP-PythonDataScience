# NLP-PythonDataScience

Projeto prático de Processamento de Linguagem Natural (PLN) e Ciência de Dados em Python aplicado à análise de sentimentos em avaliações reais de e-commerce brasileiro (**B2W-Reviews01** — Americanas.com, `132.373` registros).

O repositório reúne tanto a **auditoria exploratória completa da base bruta** quanto um **estudo comparativo controlado** entre cinco arquiteturas clássicas e profundas de PLN avaliadas sobre exatamente a mesma partição de dados.

---

## Estrutura do Repositório

- `NLP_Analise_Sentimentos_B2W_Reviews.ipynb`: Pipeline completo de preparação, ajuste de hiperparâmetros em validação, avaliação estatística com intervalo de confiança de 95%, análise qualitativa de erros e inferência em frases com negação/dupla negação para cinco modelos:
  1. **`spaCy` (`pt_core_news_md`) + Regressão Logística** (média de vetores normalizados de 300 dimensões);
  2. **`TextCNN`** (`Conv1D` com janelas `k = 2, 3, 4` + `GlobalMaxPooling1D` e camada `Embedding` inicializada com vetores do `spaCy`);
  3. **`LSTM` Unidirecional** (`Embedding` com `mask_zero=True`);
  4. **`BiLSTM` Bidirecional** (`Bidirectional(LSTM)` + avaliação de estabilidade com múltiplas sementes);
  5. **`BERTimbau`** (`neuralmind/bert-base-portuguese-cased`) com *transfer learning* e *fine-tuning* em GPU.
- `Analise_Exploratoria_B2W_Reviews01.ipynb`: Investigação estatística das 14 colunas originais da base `B2W-Reviews01`, cobrindo padrões de ausência não aleatória (*MNAR*), impacto de itens sem marca cadastrada (*marketplace*), assimetria de volume textual por nota, contradições entre estrelas e recomendação (`recommend_to_a_friend`) e a falsa neutralidade das avaliações de 3 estrelas.

---

## Resumo dos Resultados Experimentais

Todos os classificadores foram avaliados sob o mesmo protocolo experimental (classificação binária polarizada: notas `1–2` = Negativo vs. notas `4–5` = Positivo; amostra balanceada após deduplicação com `6.000` textos de treino, `2.000` de validação e `2.000` de teste; `SEED = 42`):

| Modelo | Acurácia no Teste (IC 95%) | F1-score (Macro) | Erros (em 2.000) | Parâmetros | Dupla Negação (*"Não tenho nenhuma reclamação, adorei a compra."*) |
|---|---|---|---|---|---|
| `spaCy` (vetor médio) + Regressão Logística | 94,75% (±0,98 p.p.) | 0,9475 | 105 | 301 | Erro (6,53% Positivo) |
| `TextCNN` + embeddings `spaCy` | 95,55% (±0,90 p.p.) | 0,9555 | 89 | 2.063.837 | Acerto (99,82% Positivo) |
| `LSTM` Unidirecional | 94,50% (±1,00 p.p.) | 0,9450 | 110 | 777.153 | Erro (22,69% Positivo) |
| `BiLSTM` Bidirecional | 95,60% (±0,90 p.p.) | 0,9560 | 88 | 388.737 | Erro (20,60% Positivo) |
| **`BERTimbau` (*fine-tuning*)** | **97,00% (±0,75 p.p.)** | **0,9700** | **60** | **~108,9 milhões** | **Acerto (99,64% Positivo)** |

---

## Fonte dos Dados e Execução

Os notebooks carregam automaticamente o dataset público [B2W-Reviews01](https://github.com/americanas-tech/b2w-reviews01) diretamente via URL oficial caso o arquivo `B2W-Reviews01.csv` não esteja presente localmente, podendo ser executados tanto localmente quanto no Google Colab (recomenda-se GPU para a etapa de *fine-tuning* do `BERTimbau`).

Principais dependências:
```bash
pip install numpy pandas matplotlib scikit-learn spacy tensorflow torch transformers
python -m spacy download pt_core_news_md
```
