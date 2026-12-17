# Sales Forecasting

Predicts the next few days' sales of a small shop from its past daily
sales. It is a regression project with one important twist: **the order
of the days matters**, so the data is split by time — train on the past,
test on the most recent 30 days — instead of shuffling rows like a
normal train/test split.

## How it works

1. **Data** — by default, 365 days of synthetic demo sales (base amount
   + slow growth + weekend boost + a monthly wave + random noise). You
   can also give your own CSV with `date,sales` columns.
2. **Features for each day** (only using information from before that
   day, so nothing leaks):
   - `day_number` — lets the model learn the growth trend
   - `is_weekend` — Saturday/Sunday sales are higher
   - `lag_1` — yesterday's sales
   - `lag_7` — sales on the same weekday last week
   - `rolling_mean_7` — average of the previous 7 days
3. **Models** — Linear Regression and Random Forest, compared against a
   naive baseline ("today = same day last week"). A model is only useful
   if it beats that simple guess.
4. **Forecast** — predicts one day at a time and feeds each prediction
   back into the history, so the lag features keep working for the
   next day.

## How to run

```bash
pip install -r requirements.txt
python main.py                            # train, evaluate, forecast 7 days
python main.py forecast 14                # forecast the next 14 days
python main.py --csv data/sample_sales.csv   # use a CSV file instead
```

Example output (real run on the synthetic demo data):

```
Using 365 days of synthetic demo sales (2025-01-01 to 2025-12-31)
Train days: 328, test days (most recent): 30

Test results (lower MAE/RMSE is better, higher R2 is better):
  naive_baseline     MAE Rs   506.85   RMSE Rs   640.52   R2 0.199
  linear_regression  MAE Rs   360.31   RMSE Rs   478.04   R2 0.554
  random_forest      MAE Rs   430.15   RMSE Rs   537.15   R2 0.437

Forecasting next 7 days with linear_regression:
  2026-01-01 (Thu): Rs 8,024.26
  2026-01-02 (Fri): Rs 8,077.88
  2026-01-03 (Sat): Rs 9,246.62
  2026-01-04 (Sun): Rs 9,193.34
  2026-01-05 (Mon): Rs 7,977.56
  2026-01-06 (Tue): Rs 8,079.00
  2026-01-07 (Wed): Rs 8,061.36
```

## How to run the tests

```bash
python -m unittest test_sales_forecasting.py -v
```

15 tests, covering data generation, lag/rolling features, the
time-based split, CSV loading, and that Linear Regression actually
beats the naive baseline on the test days.

## Honest limitations

- The demo data is **synthetic** — I made up the pattern myself, so
  these scores only show the method works, not that it will forecast a
  real shop this well. Real sales have festivals, offers, stock-outs
  and weather, none of which are in the features.
- R2 is only 0.554 even on clean synthetic data, mostly because of the
  random noise I added — daily sales are genuinely hard to pin down.
- Forecasting feeds predictions back as if they were real sales, so
  errors build up the further ahead you go. 7 days is reasonable;
  90 days would just be guessing with extra steps.
- No holiday/festival feature yet. That is the first thing I would add
  with real data.

## What I learned

- For time-based data, a random train/test split **leaks the future**
  into training and gives over-optimistic scores. Splitting by time
  (past → train, recent → test) is the honest way.
- Lag features are how you give a plain regression model a "memory":
  yesterday and same-day-last-week carry most of the signal.
- Linear Regression beat Random Forest here (MAE Rs 360 vs Rs 430)
  because sales keep growing — a tree model cannot predict values
  outside the range it saw in training, so it cannot follow a trend
  upward. That surprised me.
- Always compare against a naive baseline. Beating "same day last
  week" (MAE Rs 507) is the real test, not just having a low MAE.

## What was tough

- Getting the lag/rolling features right without leakage — the rolling
  mean must use the previous 7 days only, not include today. My first
  version included the current day and the scores looked suspiciously
  good, which is how I caught it.
- The recursive forecast: each predicted day has to be appended to the
  history before predicting the next, and it is easy to get an
  off-by-one in the dates.
