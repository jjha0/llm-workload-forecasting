import numpy as np
import pandas as pd


TARGET_NAMES = [
    "requests",
    "input_tokens",
    "output_tokens"
]


# 1. WAPE (%)
def wape(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    denominator = np.sum(np.abs(y_true))

    if denominator == 0:
        return np.nan

    return (
        np.sum(np.abs(y_true - y_pred))
        / denominator * 100
    )


# 2. MASE
def mase(y_true, y_pred, train_values):

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    train_values = np.asarray(train_values, dtype=np.float64)

    if len(train_values) < 2:
        return np.nan

    denominator = np.mean(
        np.abs(np.diff(train_values))
    )

    if denominator == 0:
        return np.nan

    return (
        np.mean(np.abs(y_true - y_pred))
        / denominator
    )


# 4. 변수별 전체 예측 성능 평가
def evaluate(y_true, y_pred, train_values):

    results = []

    for i, target in enumerate(TARGET_NAMES):

        results.append({
            "target": target,
            "WAPE": wape(
                y_true[:, :, i],
                y_pred[:, :, i]
            ),
            "MASE": mase(
                y_true[:, :, i],
                y_pred[:, :, i],
                train_values[:, i]
            )
        })

    return pd.DataFrame(results)


# 5. 예측 시점별 성능 평가
def evaluate_by_horizon(y_true, y_pred, train_values):

    results = []

    for h in range(y_true.shape[1]):

        for i, target in enumerate(TARGET_NAMES):

            results.append({
                "step": h + 1,
                "minutes": (h + 1) * 5,
                "target": target,
                "WAPE": wape(
                    y_true[:, h, i],
                    y_pred[:, h, i]
                ),
                "MASE": mase(
                    y_true[:, h, i],
                    y_pred[:, h, i],
                    train_values[:, i]
                )
            })

    return pd.DataFrame(results)


