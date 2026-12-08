# NLP-PythonDataScience

Projeto prático de Processamento de Linguagem Natural (PLN) e Ciência de Dados em Python aplicado à análise de sentimentos em avaliações reais de e-commerce brasileiro (**B2W-Reviews01** — Americanas.com, `132.373` registros).

O repositório está organizado em três cadernos progressivos de modelagem — do Machine Learning clássico ao *fine-tuning* de Transformers em português — acompanhados de uma auditoria exploratória completa da base bruta.

---

## Estrutura do Repositório

- `NLP_01_ML_e_TextCNN_B2W.ipynb` — **Machine Learning Clássico e Redes Convolucionais 1D:**
  - **Abordagem C:** `spaCy` (`pt_core_news_md`, média dos vetores normalizados de 300 dimensões) + `StandardScaler` + Regressão Logística.
  - **Abordagem D:** `TextCNN` (`Conv1D` com janelas paralelas `k = 2, 3, 4` + `GlobalMaxPooling1D`) com camada `Embedding` inicializada pelos vetores pré-treinados do `spaCy`.
- `NLP_02_LSTM_e_BiLSTM_B2W.ipynb` — **Redes Neurais Recorrentes:**
  - **Modelo 1:** `LSTM` Unidirecional com vocabulário construído exclusivamente no treino (`MIN_FREQ = 2`) e máscara de *padding* (`mask_zero=True`).
  - **Modelo 2:** `BiLSTM` (LSTM Bidirecional) e avaliação de estabilidade estatística com múltiplas sementes aleatórias.
- `NLP_03_Transformers_BERTimbau_B2W.ipynb` — **Arquitetura Transformer e Transfer Learning:**
  - *Fine-tuning* supervisionado do modelo pré-treinado `BERTimbau` (`neuralmind/bert-base-portuguese-cased`) com tokenização *WordPiece*, autoatenção contextual profunda e consolidação comparativa de todas as abordagens.
- `Analise_Exploratoria_B2W_Reviews01.ipynb` — **Análise Exploratória e Auditoria de Dados:**
  - Investigação estatística das 14 colunas originais da base `B2W-Reviews01`, cobrindo padrões de ausência não aleatória (*MNAR*), efeito *marketplace* em itens sem marca cadastrada, assimetria de comprimento textual por nota, contradições entre estrelas e recomendação (`recommend_to_a_friend`) e a falsa neutralidade das avaliações de 3 estrelas.

---

## Resumo dos Resultados Experimentais

Todos os classificadores foram avaliados sob o mesmo protocolo experimental (classificação binária polarizada: notas `1–2` = Negativo vs. notas `4–5` = Positivo; amostra balanceada após deduplicação com `6.000` textos de treino, `2.000` de validação e `2.000` de teste; `SEED = 42`):

| Caderno | Modelo | Acurácia no Teste (IC 95%) | F1-score (Macro) | Erros (em 2.000) | Parâmetros | Dupla Negação (*"Não tenho nenhuma reclamação, adorei a compra."*) |
|---|---|---|---|---|---|---|
| `NLP 01` | `spaCy` (vetor médio) + Regressão Logística | 94,75% (±0,98 p.p.) | 0,9475 | 105 | 301 | Erro (6,53% Positivo) |
| `NLP 01` | `TextCNN` + embeddings `spaCy` | 95,55% (±0,90 p.p.) | 0,9555 | 89 | 2.063.837 | Acerto (99,82% Positivo) |
| `NLP 02` | `LSTM` Unidirecional | 94,50% (±1,00 p.p.) | 0,9450 | 110 | 777.153 | Erro (22,69% Positivo) |
| `NLP 02` | `BiLSTM` Bidirecional | 95,60% (±0,90 p.p.) | 0,9560 | 88 | 388.737 | Erro (20,60% Positivo) |
| **`NLP 03`** | **`BERTimbau` (*fine-tuning*)** | **97,00% (±0,75 p.p.)** | **0,9700** | **60** | **~108,9 milhões** | **Acerto (99,64% Positivo)** |

---

## Fonte dos Dados e Execução

Cada caderno é autocontido e carrega automaticamente o dataset público [B2W-Reviews01](https://github.com/americanas-tech/b2w-reviews01) diretamente via URL oficial caso o arquivo `B2W-Reviews01.csv` não esteja presente localmente, funcionando tanto em máquina local quanto no Google Colab (recomenda-se GPU para o *fine-tuning* do `BERTimbau`).

Principais dependências:
```bash
pip install numpy pandas matplotlib scikit-learn spacy tensorflow torch transformers
python -m spacy download pt_core_news_md
```
