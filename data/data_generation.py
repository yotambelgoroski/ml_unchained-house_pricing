"""Generate synthetic house pricing data based on square meters."""

import numpy as np
import pandas as pd
from dataclasses import asdict
from pathlib import Path

from house_pricing.model import HousePrice

# Realistic Israeli/European market constants (EUR)
BASE_PRICE = 50_000        # fixed costs (land registration, etc.)
PRICE_PER_SQM = 2_500      # price per square meter
NOISE_STD_FRACTION = 0.12  # 12% standard-deviation noise relative to true price

MIN_SQM = 30
MAX_SQM = 300


def generate_dataset(n_samples: int, random_state: int = 42) -> list[HousePrice]:
    """Return a list of HousePrice instances.

    Price is generated as:
        price = BASE_PRICE + PRICE_PER_SQM * sqm + gaussian_noise
    """
    rng = np.random.default_rng(random_state)

    sqm = rng.uniform(MIN_SQM, MAX_SQM, size=n_samples).round(1)
    true_price = BASE_PRICE + PRICE_PER_SQM * sqm
    noise = rng.normal(loc=0, scale=NOISE_STD_FRACTION * true_price)
    price = (true_price + noise).round(2)

    return [HousePrice(sqm=float(s), price=float(p)) for s, p in zip(sqm, price)]


def save_datasets(
    train_path: Path,
    test_path: Path,
    n_train: int = 10,
    n_test: int = 3,
    random_state: int = 42,
) -> tuple[list[HousePrice], list[HousePrice]]:
    """Generate and persist train/test CSVs. Returns (train, test)."""
    train = generate_dataset(n_train, random_state=random_state)
    test = generate_dataset(n_test, random_state=random_state + 1)

    train_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(h) for h in train]).to_csv(train_path, index=False)
    pd.DataFrame([asdict(h) for h in test]).to_csv(test_path, index=False)

    print(f"Saved {len(train)} training samples  → {train_path}")
    print(f"Saved {len(test)} test samples       → {test_path}")

    return train, test


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    save_datasets(
        train_path=project_root / "data" / "train.csv",
        test_path=project_root / "data" / "test.csv",
    )
