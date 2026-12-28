<p align="center">
  <img src="docs/banner.svg" alt="Laptop Price Prediction: messy specs in, a fair price out" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-1A6FB5?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/SHAP-6A4CE2?style=for-the-badge" alt="SHAP">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

<p align="center">
  <b>Predicts a laptop's list price from its specifications with a 14.3% average error on laptop families it has never seen, then estimates a used price and checks whether a seller's asking price is fair.</b><br>
  Course project for INT234 Predictive Analytics.
</p>

<p align="center">
  <a href="https://laptop-price-prediction-int234.streamlit.app"><img src="https://img.shields.io/badge/Open_the_live_dashboard-FFD23F?style=for-the-badge&logo=streamlit&logoColor=0F2A33" alt="Open the live dashboard"></a>
</p>

<p align="center">
  <a href="#-results">Results</a> · <a href="#-key-findings">Findings</a> · <a href="#-how-it-works">How it works</a> · <a href="#-quick-start">Quick start</a>
</p>

<p align="center">
  <img src="docs/stats.svg" alt="1,244 clean listings, 26 of 26 known errors caught, 15 models compared, R squared 0.822, 14.3% average error" width="100%">
</p>

<p align="center">
  <img src="docs/screenshots/price.jpg" alt="Price page: a used price of ₹23,407 on a yellow shelf label, the likely range, and a verdict on a ₹30,000 asking price" width="100%"><br>
  <sub>Enter the specifications and the asking price. The label shows the estimate, the likely range and a verdict.</sub>
</p>

> [!IMPORTANT]
> The dataset has **no condition or age column**, and nothing in it marks a listing as used. The model predicts the **list price**. The used price is a separate step based on depreciation assumptions that you can change in the dashboard; it is not learned from data.

## ✨ What makes it different

<table>
  <tr>
    <td width="50%" valign="top"><h4>🧹 Cleaning that was checked</h4>The raw file hides values such as a 35.6 inch notebook and a 0.0002 kg ultrabook. The rules caught all 26 known errors with no false alarms, compared with an older public copy of the data.</td>
    <td width="50%" valign="top"><h4>🔒 No near-copies in the test set</h4>The same laptop is often listed with several RAM and storage options. Each laptop family stays entirely in train or test. A random split would have made the error look 9% smaller.</td>
  </tr>
  <tr>
    <td valign="top"><h4>📏 A range, not only a number</h4>Every estimate comes with a likely price range built from cross-validation errors, and its real coverage on test data is reported.</td>
    <td valign="top"><h4>🔍 Every price is explained</h4>SHAP shows how much the processor, RAM, storage and other parts moved each estimate.</td>
  </tr>
</table>

## 📊 Results

Reproduce with `python train.py`. The model was chosen by cross-validation; the test set was not used for training, tuning or selection.

**Test set: 232 laptops from 143 unseen families**

| Model | MAE | RMSE | R² | MAPE |
| --- | ---: | ---: | ---: | ---: |
| Baseline (median price) | ₹30,429 | ₹43,787 | -0.126 | 58.1% |
| Multiple Linear Regression | ₹12,688 | ₹18,874 | 0.791 | 19.4% |
| **XGBoost (tuned)** | **₹9,829** | **₹17,408** | **0.822** | **14.3%** |

95% intervals for XGBoost: MAE ₹7,586 to ₹12,484, R² 0.749 to 0.878. The 90% price range contained the real price for 86.6% of test laptops.

<details>
<summary><b>All 15 models in cross-validation</b></summary>

| Model | MAE | R² |
| --- | ---: | ---: |
| XGBoost (tuned) | ₹8,456 | 0.869 |
| Blend of tuned models | ₹8,528 | 0.864 |
| XGBoost | ₹8,561 | 0.865 |
| Gradient Boosting | ₹8,928 | 0.856 |
| SVR (tuned) | ₹9,233 | 0.842 |
| SVR | ₹9,507 | 0.811 |
| Random Forest (tuned) | ₹9,524 | 0.828 |
| Random Forest | ₹9,664 | 0.823 |
| Neural Network (MLP) | ₹9,802 | 0.832 |
| Polynomial (degree 2) + Ridge | ₹10,080 | 0.809 |
| KNN | ₹11,314 | 0.773 |
| Multiple Linear | ₹11,457 | 0.748 |
| Decision Tree | ₹13,291 | 0.684 |
| Simple Linear (RAM only) | ₹18,264 | 0.546 |
| Baseline (median) | ₹27,530 | -0.062 |

</details>

## 💡 Key findings

<p align="center"><img src="reports/figures/10_price_factors.png" alt="Processor 29%, RAM 14%, storage 13% of total SHAP impact" width="75%"></p>

- **Processor, RAM and storage** carry 56% of the impact on predicted price. Brand carries 5% once the hardware is known.
- **8 GB laptops with an SSD** have a median price of ₹63,616, against ₹42,517 without one.
- **Premium laptops are the weak spot.** Above ₹1.2 lakh the average error is ₹29,638 and the model usually predicts too low.
- **Three hardware segments** appear with K-Means: everyday, thin and light, and performance.

These are patterns in listings, not proof that changing one part causes a price change.

## 🔧 How it works

<p align="center"><img src="docs/architecture.svg" alt="Clean, split by laptop family, build features, compare, tune, test once, explain" width="100%"></p>

Gap filling, scaling and encoding all sit inside the model pipeline, so each fold learns them from its own training rows. Models are trained on log(price), except the simple RAM-only line.

## 🚀 Quick start

```bash
git clone https://github.com/s-shekhar-07/laptop-price-prediction.git
cd laptop-price-prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

On Windows PowerShell, use `python -m venv .venv` and `.venv\Scripts\activate` instead of the third line. Python 3.12 or newer is needed.

The trained model is included. To rebuild it and every number on this page:

```bash
pip install -r requirements-dev.txt
python train.py
python -m pytest
```

`train.py` takes about 2 minutes on a 2-core machine. The 40 tests pass on Python 3.13 and 3.14 with the pinned versions. Other library versions can shift the results slightly.

## 🧩 Dashboard

| Page | What you can do |
| --- | --- |
| Price a laptop | Get a list price, a used price and a likely range. Check an asking price, see what each specification adds, what an upgrade is worth, and how the value falls with age |
| Compare two | Put two laptops side by side and see which parts explain the price gap |
| Find by budget | Search the listings by budget and needs, ranked by how far they sit below their estimate |
| Price a list | Upload a CSV and download a price for every row. Rows with errors say what to fix |
| Market | Filter the listings and see prices by brand, RAM, processor generation and segment |
| Model | See test results, the model comparison, price factors and weak spots |

Try it at [laptop-price-prediction-int234.streamlit.app](https://laptop-price-prediction-int234.streamlit.app). It has light and dark themes and works on a phone.

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/screenshots/compare.jpg" alt="Compare two laptops, with the reasons for the price gap"></td>
    <td align="center" width="50%"><img src="docs/screenshots/find.jpg" alt="Laptops within a budget, ranked by value"></td>
  </tr>
  <tr>
    <td align="center"><sub>Why one laptop costs more than another</sub></td>
    <td align="center"><sub>What a budget can buy</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/market.jpg" alt="Market page with prices by brand, RAM and processor generation"></td>
    <td align="center"><img src="docs/screenshots/bulk.jpg" alt="Prices for every row of an uploaded CSV"></td>
  </tr>
  <tr>
    <td align="center"><sub>How the market prices laptops</sub></td>
    <td align="center"><sub>A whole list priced at once</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/model.jpg" alt="Model results and weak spots"></td>
    <td align="center"><img src="docs/screenshots/price_dark.jpg" alt="Price page in the dark theme"></td>
  </tr>
  <tr>
    <td align="center"><sub>How far to trust the estimate</sub></td>
    <td align="center"><sub>Dark theme</sub></td>
  </tr>
</table>

## 📚 Reference

| Document | What it covers |
| --- | --- |
| [Requirements](docs/requirements.md) | Users, questions and metrics |
| [ADR 001](docs/adr/001-split-by-laptop-family.md) | Why the data is split by laptop family |
| [Data dictionary](docs/data_dictionary.md) | Every column, feature and output file |
| [Build log](docs/log.md) | Findings and fixes, in order |
| [Notebook](notebooks/laptop_price_prediction.ipynb) | The full analysis with outputs |

<details>
<summary><b>Repository layout</b></summary>

```
app/dashboard.py     dashboard entry point
app/views/           one file for each dashboard page
data/raw/            original CSV and the reference copy
data/processed/      cleaned data
notebooks/           full analysis with outputs
src/                 cleaning, features, models, split, explanation, resale, pricing
models/              trained model
docs/                requirements, decisions, data dictionary, screenshots
reports/             metrics, comparison, test predictions, figures
tests/               automated tests
train.py             runs the whole pipeline
```

</details>

<details>
<summary><b>Limits</b></summary>

- 1,244 laptops, mostly with 6th to 8th generation Intel processors, so current models are out of range.
- List prices, not real used sale prices.
- The reference copy was also consulted while writing the cleaning rules, so 26 of 26 is a verification, not an independent test.
- Hardware tiers for processors and graphics cards were assigned by hand.

</details>

**Data:** [Uncleaned Laptop Price Dataset](https://www.kaggle.com/datasets/ehtishamsadiq/uncleaned-laptop-price-dataset) on Kaggle. Details in [data/DATA_SOURCE.md](data/DATA_SOURCE.md).

**Font:** Anek Latin by Ek Type, SIL Open Font License.

**Author:** Shashank Shekhar Behera
