"""Run the sales forecasting project from the command line.

Examples:
    python main.py                 # train, evaluate, forecast 7 days
    python main.py forecast 14     # forecast the next 14 days
    python main.py --csv data/sample_sales.csv
"""

import sys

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


def main(argv):
    days_ahead = 7
    csv_path = None
    args = list(argv)
    if "--csv" in args:
        index = args.index("--csv")
        csv_path = args[index + 1]
        del args[index:index + 2]
    if args and args[0] == "forecast":
        days_ahead = int(args[1]) if len(args) > 1 else 7

    if csv_path:
        dates, sales = load_csv(csv_path)
        print(f"Loaded {len(sales)} days of sales from {csv_path}")
    else:
        dates, sales = make_data()
        print(f"Using {len(sales)} days of synthetic demo sales "
              f"({dates[0]} to {dates[-1]})")

    X, y, _ = build_features(dates, sales)
    X_train, X_test, y_train, y_test = time_split(X, y, test_days=30)
    print(f"Train days: {len(y_train)}, test days (most recent): {len(y_test)}")
    print()

    models = train_models(X_train, y_train)
    results = {"naive_baseline": naive_baseline(X_test, y_test)}
    for name, model in models.items():
        results[name] = evaluate(model, X_test, y_test)

    print("Test results (lower MAE/RMSE is better, higher R2 is better):")
    for name, scores in results.items():
        print(f"  {name:18s} MAE Rs {scores['mae']:8.2f}   "
              f"RMSE Rs {scores['rmse']:8.2f}   R2 {scores['r2']:.3f}")
    print()

    # Forecast with whichever model had the lowest MAE on the test days.
    best_name = min(models, key=lambda name: results[name]["mae"])
    print(f"Forecasting next {days_ahead} days with {best_name}:")
    for day, predicted in forecast_next_days(
            models[best_name], dates, sales, days_ahead):
        print(f"  {day} ({day.strftime('%a')}): Rs {predicted:,.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
