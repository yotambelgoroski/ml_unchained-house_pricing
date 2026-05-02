"""Tests for data generation and the HousePrice model."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from data.data_generation import generate_dataset
from house_pricing.model import HousePrice


# ── Data generation ────────────────────────────────────────────────────────────

class TestDataGeneration:
    def test_returns_dataframe_with_correct_columns(self):
        df = generate_dataset(n_samples=100)
        assert list(df.columns) == ["sqm", "price"]

    def test_correct_number_of_samples(self):
        df = generate_dataset(n_samples=50)
        assert len(df) == 50

    def test_sqm_within_bounds(self):
        df = generate_dataset(n_samples=500)
        assert df["sqm"].between(30, 300).all()

    def test_prices_are_positive(self):
        df = generate_dataset(n_samples=500)
        assert (df["price"] > 0).all()

    def test_reproducibility(self):
        df1 = generate_dataset(n_samples=100, random_state=0)
        df2 = generate_dataset(n_samples=100, random_state=0)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_produce_different_data(self):
        df1 = generate_dataset(n_samples=100, random_state=0)
        df2 = generate_dataset(n_samples=100, random_state=1)
        assert not df1["sqm"].equals(df2["sqm"])


# ── HousePrice model ───────────────────────────────────────────────────────────

class TestHousePrice:
    @pytest.fixture()
    def trained_model(self) -> HousePrice:
        df = generate_dataset(n_samples=800)
        return HousePrice().fit(df[HousePrice.FEATURE_COLS], df[HousePrice.TARGET_COL])

    def test_fit_returns_self(self):
        df = generate_dataset(n_samples=50)
        model = HousePrice()
        result = model.fit(df[HousePrice.FEATURE_COLS], df[HousePrice.TARGET_COL])
        assert result is model

    def test_predict_single_value(self, trained_model):
        preds = trained_model.predict(100.0)
        assert preds.shape == (1,)

    def test_predict_list(self, trained_model):
        preds = trained_model.predict([50.0, 100.0, 150.0])
        assert preds.shape == (3,)

    def test_predictions_are_positive(self, trained_model):
        preds = trained_model.predict(np.linspace(30, 300, 50).tolist())
        assert (preds > 0).all()

    def test_larger_sqm_yields_higher_price(self, trained_model):
        assert trained_model.predict(250.0)[0] > trained_model.predict(50.0)[0]

    def test_r2_above_threshold(self, trained_model):
        df = generate_dataset(n_samples=300, random_state=99)
        y_pred = trained_model.predict(df["sqm"].tolist())
        assert r2_score(df[HousePrice.TARGET_COL], y_pred) >= 0.85

    def test_save_and_load(self, trained_model, tmp_path):
        trained_model.save(tmp_path)
        loaded = HousePrice.load(tmp_path)
        original_pred = trained_model.predict(120.0)
        loaded_pred = loaded.predict(120.0)
        np.testing.assert_array_almost_equal(original_pred, loaded_pred)

    def test_load_raises_if_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            HousePrice.load(tmp_path)
