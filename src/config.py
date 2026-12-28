from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "laptopData.csv"
REFERENCE = ROOT / "data" / "raw" / "reference_laptop_data.csv"
CLEAN = ROOT / "data" / "processed" / "laptops_clean.csv"
MODEL = ROOT / "models" / "price_model.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42
TEST_SIZE = 0.2
FOLDS = 5
INTERVAL = 0.90

NUMERIC = ["Ram", "Inches", "Weight", "ppi", "cpu_ghz", "cpu_gen", "cpu_tier",
           "gpu_tier", "ssd_gb", "hdd_gb", "flash_gb", "total_storage_gb"]
BINARY = ["touchscreen", "ips"]
CATEGORICAL = ["Company", "TypeName", "cpu_family", "cpu_class", "gpu_brand", "os_group"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
SIGNATURE = ["Company", "TypeName", "ScreenResolution", "Cpu", "Gpu"]
