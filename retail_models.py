import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DAILY_LAGS = (1, 7, 14)


def lag_features(history, dates, positions, lags, use_weekday):
    lagged = history[positions[:, None] - np.array(lags)]
    if use_weekday:
        weekday = np.eye(7)[dates[positions].dayofweek]
        return np.column_stack((lagged, weekday))
    return lagged


def forecast_regressors(train, future_index, lags, use_weekday):
    values = train.to_numpy()
    steps = len(future_index)
    dates = train.index.append(future_index)
    positions = np.arange(max(lags), len(train))
    features = lag_features(values, dates, positions, lags, use_weekday)
    regressors = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Бустинг": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=2,
            min_samples_leaf=2, random_state=42,
        ),
    }
    predictions = {}
    for name, model in regressors.items():
        model.fit(features, values[positions])
        history = np.r_[values, np.zeros(steps)]
        for position in range(len(train), len(dates)):
            row = lag_features(history, dates, np.array([position]), lags, use_weekday)
            history[position] = max(0.0, model.predict(row)[0])
        predictions[name] = history[-steps:]
    return predictions
