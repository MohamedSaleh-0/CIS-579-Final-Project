import argparse
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from generate_training_data import FEATURE_COLUMNS, TARGET_COLUMN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="output/train.csv")
    parser.add_argument("--test-csv", default="output/test.csv")
    parser.add_argument("--model-out", default="output/learned_heuristic.joblib")
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path = Path(args.train_csv)
    test_path = Path(args.test_csv)
    model_path = Path(args.model_out)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]

    for name, frame in (("training", train), ("testing", test)):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} CSV is missing columns: {missing}")
        frame.dropna(subset=required, inplace=True)
        if frame.empty:
            raise ValueError(f"{name} CSV contains no usable rows")

    x_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train[TARGET_COLUMN].to_numpy(dtype=float)
    x_test = test[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test[TARGET_COLUMN].to_numpy(dtype=float)

    model = RandomForestRegressor(n_estimators=args.trees, min_samples_leaf=2, max_features=0.9, random_state=args.seed, n_jobs=-1)
    print(f"Training Random Forest on {len(train):,} examples: ")
    model.fit(x_train, y_train)

    predictions = np.maximum(0.0, model.predict(x_test))
    manhattan_predictions = test["manhattan_distance"].to_numpy(dtype=float)
    model_mae = mean_absolute_error(y_test, predictions)
    model_rmse = math.sqrt(mean_squared_error(y_test, predictions))
    manhattan_mae = mean_absolute_error(y_test, manhattan_predictions)
    manhattan_rmse = math.sqrt(mean_squared_error(y_test, manhattan_predictions))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS, "target_column": TARGET_COLUMN}, model_path)

    metrics_path = model_path.parent / "model_test_metrics.csv"
    pd.DataFrame([{"heuristic": "Manhattan", "MAE": manhattan_mae, "RMSE": manhattan_rmse},
                  {"heuristic": "Random Forest", "MAE": model_mae, "RMSE": model_rmse}]).to_csv(metrics_path, index=False)

    print("\nHeld-out map prediction accuracy")
    print(f"Manhattan MAE:    {manhattan_mae:.3f}")
    print(f"Random Forest MAE:{model_mae:.3f}")
    print(f"Manhattan RMSE:   {manhattan_rmse:.3f}")
    print(f"Random Forest RMSE:{model_rmse:.3f}")
    print(f"\nSaved model: {model_path.resolve()}")
    print(f"Saved metrics: {metrics_path.resolve()}")


if __name__ == "__main__":
    main()
