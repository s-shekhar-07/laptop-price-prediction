# Data source

| File | What it is |
| --- | --- |
| `raw/laptopData.csv` | Uncleaned Laptop Price Dataset, 1,303 rows. Original: https://www.kaggle.com/datasets/ehtishamsadiq/uncleaned-laptop-price-dataset. This copy came from a public GitHub mirror: https://github.com/gintuvedula/laptop-price-prediction-for-smarttech-co. |
| `raw/reference_laptop_data.csv` | Older public copy of the same listings without the injected errors. From https://github.com/campusx-official/laptop-price-predictor-regression-project. Used only to check the cleaning. |
| `processed/laptops_clean.csv` | Output of `train.py`, 1,244 rows. Blank cells are impossible values that the model pipeline fills. |

Prices are treated as Indian rupees. The values are consistent with euro prices multiplied by 53.28, so they reflect an old exchange rate.

The dataset has no `condition` or `age` column.
