# Requirements: Used Laptop Price Prediction

## 1. Purpose

Sellers and buyers of laptops often guess a price from the brand name alone. This project predicts a price from the full specification, shows how certain that price is, and explains which parts of the specification drive it.

**Project type:** regression. **Target:** `Price` in rupees.

## 2. Users

| User | Goal | Dashboard page |
| :--- | :--- | :--- |
| **Buyer** | Check whether an asking price is fair | Price a laptop, Compare two |
| **Buyer on a budget** | See what a budget can get | Find by budget |
| **Individual seller** | Set a price that will sell | Price a laptop |
| **Shop or college selling old stock** | Price many laptops at once | Price a list |
| **Market analyst** | Understand price patterns | Market |
| **Reviewer** | Judge how far the model can be trusted | Model |

## 3. Questions and where they are answered

| # | Question | Answered in |
| :--- | :--- | :--- |
| 1 | What is a laptop with these specifications worth? | Price a laptop |
| 2 | How certain is that estimate? | Likely range on the price label |
| 3 | Is the seller's asking price fair? | Deal check on Price a laptop |
| 4 | Which specifications raise or lower this price? | Why this price |
| 5 | How much is an upgrade worth? | What upgrades add |
| 6 | Why does one laptop cost more than another? | Compare two |
| 7 | Which specifications matter most overall? | Model page, notebook section 9 |
| 8 | How do brand, RAM, storage and processor generation relate to price? | Market page, notebook section 4 |
| 9 | Do laptops form natural groups? | Market page, notebook section 10 |
| 10 | Which model predicts best, and by how much? | Model page, notebook sections 7 and 8 |
| 11 | Where is the model weak? | Model page, error by price band |

## 4. Metrics

| Metric | Definition | Use |
| :--- | :--- | :--- |
| **MAE** | Mean of the absolute errors, in rupees | Chooses the model |
| **RMSE** | Square root of the mean squared error, in rupees | Shows the effect of large errors |
| **R²** | Share of price variation explained; 0 equals always predicting the mean | Overall fit |
| **MAPE** | Mean absolute error as a percentage of the real price | Compares cheap and costly laptops |
| **Range coverage** | Share of test laptops whose real price falls in the 90% range | Checks the likely range |

## 5. Constraint

The problem statement asks for `condition`, but the suggested dataset has no condition or age column. The model therefore predicts the list price, and `src/resale.py` applies stated depreciation assumptions to estimate a used price. No condition data was invented.
