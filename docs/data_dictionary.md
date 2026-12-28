# Data dictionary

## `data/raw/laptopData.csv`

1,303 rows as published, with errors. All columns except `Price` are text. `Unnamed` index columns are dropped on load.

## `data/processed/laptops_clean.csv`

1,244 rows, written by `train.py`.

| Column | Type | Blank | Description |
| :--- | :--- | ---: | :--- |
| `row_id` | int | 0 | Row position in the raw file |
| `Company` | text | 0 | Brand, 19 values |
| `TypeName` | text | 0 | Notebook, Ultrabook, Gaming, 2 in 1 Convertible, Workstation or Netbook |
| `Inches` | float | 10 | Screen size, 10.1 to 18.4 |
| `ScreenResolution` | text | 0 | Panel type and resolution |
| `Cpu` | text | 0 | Processor and clock speed, 118 values |
| `Ram` | float | 4 | RAM in GB |
| `Memory` | text | 1 | Storage size and type |
| `Gpu` | text | 0 | Graphics card, 105 values |
| `OpSys` | text | 0 | Operating system |
| `Weight` | float | 11 | Weight in kg, 0.69 to 4.7 |
| `Price` | float | 0 | List price in rupees, ₹9,271 to ₹3,24,955. The target |

Blanks are missing or impossible raw values. The model pipeline fills them using training data only.

## Model features

Built by `LaptopFeatures` in `src/features.py`.

| Feature | Source | Description |
| :--- | :--- | :--- |
| `Ram`, `Inches`, `Weight` | same column | Numeric, gaps filled |
| `ppi` | resolution and size | Pixels per inch |
| `touchscreen`, `ips` | `ScreenResolution` | 1 or 0. Retina counts as IPS |
| `cpu_family` | `Cpu` | Core i3, i5, i7, Celeron and others |
| `cpu_class` | `Cpu` | Ultra low power, low power, standard or high performance |
| `cpu_gen` | `Cpu` | Intel Core generation, 0 when not known |
| `cpu_ghz` | `Cpu` | Clock speed |
| `cpu_tier` | `Cpu` | Strength from 1 to 6, assigned by hand |
| `gpu_brand` | `Gpu` | Graphics maker |
| `gpu_tier` | `Gpu` | Strength from 1 to 7, assigned by hand |
| `ssd_gb`, `hdd_gb`, `flash_gb`, `total_storage_gb` | `Memory` | Capacity in GB. Hybrid drives count as HDD |
| `os_group` | `OpSys` | Windows, macOS, Linux, Chrome/Android or No OS |
| `Company`, `TypeName` | same column | One-hot encoded |

## Output files in `reports/`

| File | Content |
| :--- | :--- |
| `metrics.json` | Row counts, tuned settings, test scores and intervals |
| `model_comparison.csv` | Cross-validation scores of all 15 models |
| `test_predictions.csv` | Actual price, predicted price and range for 232 test laptops |
| `listing_estimates.csv` | An estimate for every listing from a model that did not see its family |
| `price_factors_shap.csv` | Mean SHAP impact by specification |
| `price_factors_permutation.csv` | Error increase when each raw column is shuffled |
| `cleaning_audit.csv` | Known errors caught, missed and wrongly flagged |
