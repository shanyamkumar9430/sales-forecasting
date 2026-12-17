"""Tests for sales_forecasting.py. Run: python -m unittest -v"""

import os
import tempfile
import unittest
from datetime import date, timedelta

from sales_forecasting import (
    build_features,
    evaluate,
    forecast_next_days,
    load_csv,
    make_data,
    naive_baseline,
    time_split,
    train_models,
)


class TestMakeData(unittest.TestCase):
    def test_length_and_dates(self):
        dates, sales = make_data(days=100)
        self.assertEqual(len(dates), 100)
        self.assertEqual(len(sales), 100)
        self.assertEqual(dates[1] - dates[0], timedelta(days=1))

    def test_sales_are_never_negative(self):
        _, sales = make_data(days=365)
        self.assertTrue(all(s >= 0 for s in sales))

    def test_same_seed_same_data(self):
        self.assertEqual(make_data(days=50), make_data(days=50))


class TestBuildFeatures(unittest.TestCase):
    def setUp(self):
        # 10 days starting Monday 2025-01-06, sales 100, 200, ..., 1000
        self.dates = [date(2025, 1, 6) + timedelta(days=i) for i in range(10)]
        self.sales = [100.0 * (i + 1) for i in range(10)]

    def test_first_week_is_dropped(self):
        X, y, feature_dates = build_features(self.dates, self.sales)
        self.assertEqual(len(y), 3)  # 10 days - 7 dropped
        self.assertEqual(feature_dates[0], self.dates[7])

    def test_lag_features_are_correct(self):
        X, y, _ = build_features(self.dates, self.sales)
        # First feature row is day 7 (sales 800): lag_1=700, lag_7=100,
        # rolling mean of first 7 days = (100+...+700)/7 = 400
        self.assertEqual(X[0][2], 700.0)
        self.assertEqual(X[0][3], 100.0)
        self.assertEqual(X[0][4], 400.0)
        self.assertEqual(y[0], 800.0)


class TestTimeSplit(unittest.TestCase):
    def test_test_set_is_the_most_recent_days(self):
        dates, sales = make_data(days=100)
        X, y, _ = build_features(dates, sales)
        X_train, X_test, y_train, y_test = time_split(X, y, test_days=30)
        self.assertEqual(len(y_test), 30)
        self.assertEqual(len(y_train), len(y) - 30)
        # Test rows come after train rows in time (day_number bigger)
        self.assertGreater(X_test[0][0], X_train[-1][0])

    def test_invalid_test_days(self):
        dates, sales = make_data(days=50)
        X, y, _ = build_features(dates, sales)
        with self.assertRaises(ValueError):
            time_split(X, y, test_days=0)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates, cls.sales = make_data(days=365)
        X, y, _ = build_features(cls.dates, cls.sales)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = time_split(X, y)
        cls.models = train_models(cls.X_train, cls.y_train)

    def test_linear_regression_beats_naive_baseline(self):
        baseline = naive_baseline(self.X_test, self.y_test)
        scores = evaluate(
            self.models["linear_regression"], self.X_test, self.y_test)
        self.assertLess(scores["mae"], baseline["mae"])

    def test_scores_are_sane(self):
        for model in self.models.values():
            scores = evaluate(model, self.X_test, self.y_test)
            self.assertGreater(scores["mae"], 0)
            self.assertGreaterEqual(scores["rmse"], scores["mae"])
            self.assertLessEqual(scores["r2"], 1.0)

    def test_forecast_length_and_dates(self):
        forecast = forecast_next_days(
            self.models["linear_regression"], self.dates, self.sales, 7)
        self.assertEqual(len(forecast), 7)
        self.assertEqual(forecast[0][0], self.dates[-1] + timedelta(days=1))
        self.assertEqual(forecast[-1][0], self.dates[-1] + timedelta(days=7))

    def test_forecast_is_never_negative(self):
        forecast = forecast_next_days(
            self.models["random_forest"], self.dates, self.sales, 14)
        self.assertTrue(all(predicted >= 0 for _, predicted in forecast))

    def test_forecast_rejects_zero_days(self):
        with self.assertRaises(ValueError):
            forecast_next_days(
                self.models["linear_regression"], self.dates, self.sales, 0)


class TestLoadCsv(unittest.TestCase):
    def write_csv(self, text):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False)
        handle.write(text)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_loads_and_sorts_rows(self):
        rows = ["date,sales"]
        start = date(2025, 1, 1)
        # Write newest first to check sorting
        for i in reversed(range(40)):
            rows.append(f"{start + timedelta(days=i)},{1000 + i}")
        dates, sales = load_csv(self.write_csv("\n".join(rows)))
        self.assertEqual(dates[0], start)
        self.assertEqual(sales[0], 1000.0)
        self.assertEqual(len(sales), 40)

    def test_missing_columns_rejected(self):
        path = self.write_csv("day,amount\n2025-01-01,100\n")
        with self.assertRaises(ValueError):
            load_csv(path)

    def test_too_few_rows_rejected(self):
        path = self.write_csv("date,sales\n2025-01-01,100\n2025-01-02,200\n")
        with self.assertRaises(ValueError):
            load_csv(path)


if __name__ == "__main__":
    unittest.main()
