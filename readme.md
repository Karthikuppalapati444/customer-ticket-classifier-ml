# Multistage Classification Pipeline for Customer Support Tickets

This project implements a three-stage classification pipeline using Random Forest models to analyze customer support ticket data. The goal is to predict:

- **y2**: Intent  
- **y3**: Tone  
- **y4**: Resolution  

based on combined textual information from `Ticket Summary` and `Interaction content`.

---

## Data Preparation

1. Place the following CSV files in the `data/` folder:
   - `AppGallery.csv`
   - `Purchasing.csv`

2. Ensure that each CSV file contains the following columns:
   - `Ticket Summary`
   - `Interaction content`
   - `y2`, `y3`, and `y4`

---

##  Preprocessing & Embedding

1. **Concatenate** `Ticket Summary` and `Interaction content` for each record into a single string.

2. **Generate TF-IDF embeddings** from the concatenated text using:
   - `max_features=2000`
   - `min_df=4`
   - `max_df=0.90`

3. **Store** the resulting matrix for model input.

---

## Modelling Pipeline (chained)

Each ticket group (`AppGallery & Games`, `In-App Purchase`) is modelled separately with three Random Forest classifiers in a chain:

1. **Stage 1** predicts `y2` (Intent) from the TF-IDF features.
2. **Stage 2** predicts `y3` (Tone) from the TF-IDF features plus `y2`.
3. **Stage 3** predicts `y4` (Resolution) from the TF-IDF features plus `y2` and `y3`.

During training, each stage receives the true labels of the earlier stages. During testing, it receives the earlier stages' **predictions**, as it would for a new ticket.

---

## Evaluation

- **Stratified 5-fold cross-validation** (stratified on `y2`): every ticket is predicted by models that never saw it during training.
- Metrics: **accuracy** and **macro F1**. Macro F1 treats every class equally, which matters because the classes are very imbalanced.
- **Baseline:** a model that always predicts the most frequent class. A useful model should beat it.

## Results

| Group | Stage | Accuracy | Macro F1 | Baseline accuracy |
|---|---|---|---|---|
| AppGallery & Games (87 tickets) | y2 – Intent | 0.84 | 0.72 | 0.78 |
| | y3 – Tone | 0.61 | 0.57 | 0.30 |
| | y4 – Resolution | 0.52 | 0.33 | 0.22 |
| In-App Purchase (76 tickets) | y2 – Intent | 0.96 | 0.91 | 0.87 |
| | y3 – Tone | 0.91 | 0.66 | 0.75 |
| | y4 – Resolution | 0.84 | 0.60 | 0.68 |

**Key takeaways**
- The model beats the baseline at every stage, most clearly for `y3` and `y4` in AppGallery & Games (about 2× the baseline accuracy).
- Accuracy drops at each stage because there are more classes and errors from earlier stages carry forward.
- Macro F1 is much lower than accuracy for `y4` because many resolution classes have only 1–5 tickets. More data, or merging rare classes, would help most.

---

## Output

Predictions are saved to `predictions_AppGallery_and_Games.csv` and `predictions_In-App_Purchase.csv`. Each file contains the original data plus `pred_y2`, `pred_y3` and `pred_y4`.

---

## How to run

```bash
pip install -r requirements.txt
python main.py
```

---

##  Configuration

- Modify `Config.py` to change:
  - Column names (e.g., `TICKET_SUMMARY`, `INTERACTION_CONTENT`)
  - Classification targets (e.g., `CLASS_COL`)

---
