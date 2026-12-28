# ADR 001: Split the data by laptop family

## Status

Accepted

## Context

The same laptop is often listed several times with a different RAM or storage option. After cleaning there are 1,244 rows but only 711 distinct combinations of brand, type, screen, processor and graphics card. A random split places near-copies of one laptop in both the training and the test set, so the model is partly tested on laptops it has already seen.

## Decision

Rows that share brand, type, screen, processor and graphics card form one **family**. A family is kept entirely in training or entirely in testing. The same rule applies to the 5 cross-validation folds (`src/split.py`).

## Evidence

| Tuned XGBoost, cross-validation on training data | MAE |
| :--- | ---: |
| Random folds | ₹7,665 |
| Family folds | ₹8,456 |

Random folds make the error look 9% smaller.

## Consequences

- **Gain:** the reported error describes laptops the model has not seen, which is how the dashboard is used.
- **Cost:** the score is lower than projects on this dataset that use a random split, so the two should not be compared directly.
- **Check:** `test_no_laptop_family_is_shared` fails if a family ever appears on both sides.
