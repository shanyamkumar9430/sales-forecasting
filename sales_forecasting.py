"""Sales forecasting.

Given past daily sales of a small shop, estimate the next few days'
sales. This is a regression problem with a time twist: the order of
the days matters, so the train/test split is done by time (train on
the past, test on the most recent days) instead of shuffling rows.

The built-in data is synthetic (made up with a formula + noise), so
this is a learning project. You can also pass your own CSV with
``date,sales`` columns - see ``load_csv`` and main.py.
"""

import csv
import math
from datetime import date, timedelta

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Features the model sees for each day. All of them only use
# information from *before* that day, so there is no data leakage.
FEATURES = ["day_number", "is_weekend", "lag_1", "lag_7", "rolling_mean_7"]


def make_data(days=365, start=date(2025, 1, 1), random_state=42):
    """Create synthetic daily sales for a small shop (in rupees).

    Sales follow a simple pattern I chose by hand:
    a base amount, slow growth over time, higher sales on weekends,
    a gentle monthly wave, plus random noise so it is not perfectly
    predictable. Real shop data will not be this clean.
    """
    rng = np.random.default_rng(random_state)
    dates = [start + timedelta(days=i) for i in range(days)]

    sales = []
    for i, day in enumerate(dates):
        value = 5000 + 8 * i  # base + slow growth (trend)
        if day.weekday() == 5:  # Saturday
            value += 1500
        elif day.weekday() == 6:  # Sunday
            value += 900
        value += 500 * math.sin(2 * math.pi * i / 30)  # monthly wave
        value += rng.normal(0, 400)  # noise
        sales.append(round(max(value, 0), 2))

    return dates, sales


def load_csv(path):
    """Load daily sales from a CSV file with ``date,sales`` columns.

    Dates must look like 2025-01-31. Rows are sorted by date, so the
    file does not need to be in order already.
    """
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "date" not in reader.fieldnames \
                or "sales" not in reader.fieldnames:
            raise ValueError("CSV must have 'date' and 'sales' columns")
        for row in reader:
            day = date.fromisoformat(row["date"].strip())
            rows.append((day, float(row["sales"])))
    if len(rows) < 30:
        raise ValueError("Need at least 30 days of sales to forecast")
    rows.sort(key=lambda r: r[0])
    dates = [r[0] for r in rows]
    sales = [r[1] for r in rows]
    return dates, sales


def build_features(dates, sales):
    """Turn raw daily sales into (X, y, feature_dates).

    For day i the features are:
    - day_number: i, so the model can learn the growth trend
    - is_weekend: 1 on Saturday/Sunday, else 0
    - lag_1: yesterday's sales
    - lag_7: sales on the same weekday last week
    - rolling_mean_7: average of the previous 7 days

    The first 7 days are dropped because lag_7 is not known for them.
    """
    X, y, feature_dates = [], [], []
    for i in range(7, len(sales)):
        X.append([
            i,
            1 if dates[i].weekday() >= 5 else 0,
            sales[i - 1],
            sales[i - 7],
            sum(sales[i - 7:i]) / 7,
        ])
        y.append(sales[i])
        feature_dates.append(dates[i])
    return np.array(X, dtype=float), np.array(y, dtype=float), feature_dates


def time_split(X, y, test_days=30):
    """Split by time: last ``test_days`` rows are the test set.

    Shuffling (the usual random split) would leak the future into
    training for time-based data, so it is not used here.
    """
    if test_days <= 0 or test_days >= len(y):
        raise ValueError("test_days must be between 1 and len(y) - 1")
    return X[:-test_days], X[-test_days:], y[:-test_days], y[-test_days:]


def train_models(X_train, y_train):
    """Train Linear Regression and Random Forest, return a dict."""
    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def evaluate(model, X_test, y_test):
    """Return MAE, RMSE and R2 for a model on the test days."""
    predicted = model.predict(X_test)
    return {
        "mae": mean_absolute_error(y_test, predicted),
        "rmse": math.sqrt(mean_squared_error(y_test, predicted)),
        "r2": r2_score(y_test, predicted),
    }


def naive_baseline(X_test, y_test):
    """Baseline guess: today = same weekday last week (lag_7).

    A model is only useful if it beats this simple guess.
    """
    lag_7_index = FEATURES.index("lag_7")
    predicted = X_test[:, lag_7_index]
    return {
        "mae": mean_absolute_error(y_test, predicted),
        "rmse": math.sqrt(mean_squared_error(y_test, predicted)),
        "r2": r2_score(y_test, predicted),
    }


def forecast_next_days(model, dates, sales, days_ahead=7):
    """Forecast the next ``days_ahead`` days, one day at a time.

    Each predicted day is added to the history before predicting the
    next one, so lag features keep working. This also means errors
    can build up the further ahead we forecast.
    """
    if days_ahead <= 0:
        raise ValueError("days_ahead must be positive")
    history_dates = list(dates)
    history_sales = list(sales)
    forecast = []
    for _ in range(days_ahead):
        next_date = history_dates[-1] + timedelta(days=1)
        i = len(history_sales)
        features = np.array([[
            i,
            1 if next_date.weekday() >= 5 else 0,
            history_sales[-1],
            history_sales[-7],
            sum(history_sales[-7:]) / 7,
        ]], dtype=float)
        predicted = max(float(model.predict(features)[0]), 0.0)
        forecast.append((next_date, round(predicted, 2)))
        history_dates.append(next_date)
        history_sales.append(predicted)
    return forecast
