"""Train a house price prediction model and save it as a reusable artifact."""

import joblib
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression

from house_pricing.model import HousePrice

MODEL_FILENAME = "house_price_model.joblib"


def load_training_data(train_path: Path) -> list[HousePrice]:
    df = pd.read_csv(train_path)
    return [HousePrice(sqm=float(row["sqm"]), price=float(row["price"])) for _, row in df.iterrows()]


def train_model(houses: list[HousePrice]) -> LinearRegression:
    X = [[h.sqm] for h in houses]
    y = [h.price for h in houses if h.price is not None]
    model = LinearRegression()
    model.fit(X, y)
    return model


def save_model(model: LinearRegression, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, dest_path)
    print(f"Model saved → {dest_path}")


def train(train_path: Path, model_dir: Path) -> LinearRegression:
    df = load_training_data(train_path)
    model = train_model(df)
    save_model(model, model_dir / MODEL_FILENAME)
    print(f"Model trained on {len(df)} samples.")
    return model


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    train(
        train_path=project_root / "data" / "train.csv",
        model_dir=project_root / "models",
    )
