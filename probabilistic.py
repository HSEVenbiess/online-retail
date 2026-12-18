"""Дневной спрос, недельный ориентир и общая квантильная сеть."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn

from retail_data import sales_flags


QUANTILES = (0.1, 0.5, 0.9)
COLUMNS = ["P10", "P50", "P90"]
GROUPS = ["Редкие", "Умеренные", "Частые"]


def make_panel(frame, config):
    incomplete, excluded = sales_flags(frame)
    product = frame["StockCode"].str.fullmatch(r"\d{5}[A-Za-z]*", na=False)
    sales = frame.loc[product & ~incomplete & ~excluded & frame["UnitPrice"].gt(0)]
    dates = sales["InvoiceDate"].dt.normalize()
    train_end = pd.Timestamp(config["train_end"])
    windows = config["validation_windows"] + config["test_windows"]
    end = train_end + pd.Timedelta(days=windows * config["horizon"])
    calendar = pd.date_range(dates.min(), end, name="Дата")
    if end >= frame["InvoiceDate"].max().normalize():
        raise ValueError("Для теста не хватает полных дней")
    daily = sales.groupby([dates, "StockCode"])["Quantity"].sum()
    panel = daily.unstack(fill_value=0).reindex(calendar, fill_value=0)
    active = panel.loc[:train_end].gt(0).sum()
    keep = active >= config["min_active_days"]
    panel = panel.loc[:, keep].astype("float32")
    rates = active[keep] / len(panel.loc[:train_end])
    groups = pd.cut(rates, [0, *config["activity_cutoffs"], 1],
                    labels=GROUPS, include_lowest=True, right=True)
    return panel, groups.rename("Группа"), rates.rename("Активность")


def split_origins(panel, config):
    horizon = config["horizon"]
    first = panel.index.get_loc(pd.Timestamp(config["train_end"])) + 1
    test = first + config["validation_windows"] * horizon
    # Все окна начинаются в тот же день недели, что и будущие прогнозы.
    train_starts = range(first - horizon, config["context"] - 1, -7)
    return {
        "train": sorted(train_starts),
        "validation": list(range(first, test, horizon)),
        "test": list(range(test, len(panel), horizon)),
    }


def seasonal_naive(history, config):
    """На второй неделе прогноз по-прежнему опирается на последнюю известную неделю."""
    last_week = history[:, -7:]
    weeks = []
    for lag in range(7, config["horizon"] + 1, 7):
        residuals = (history[:, lag:] - history[:, :-lag])[:, -config["residual_days"]:]
        low, high = np.quantile(residuals, [0.1, 0.9], axis=1)
        bounds = np.stack((np.minimum(low, 0), np.zeros_like(low), np.maximum(high, 0)), axis=-1)
        weeks.append(last_week[:, :, None] + bounds[:, None, :])
    return np.concatenate(weeks, axis=1).clip(min=0)


def encode(history, context):
    recent = history[:, -context:]
    scale = recent.mean(axis=1, keepdims=True).clip(min=1)
    activity = (recent > 0).mean(axis=1, keepdims=True)
    features = np.column_stack((np.log1p(recent / scale), np.log1p(scale), activity))
    return torch.as_tensor(features, dtype=torch.float32), torch.as_tensor(scale, dtype=torch.float32)


def make_network(config):
    first, second = config["hidden"]
    return nn.Sequential(
        nn.Linear(config["context"] + 2, first), nn.ReLU(),
        nn.Linear(first, second), nn.ReLU(),
        nn.Linear(second, config["horizon"] * len(QUANTILES)),
        nn.Unflatten(1, (config["horizon"], len(QUANTILES))),
    )


def pinball(target, prediction):
    error = target.unsqueeze(-1) - prediction
    q = prediction.new_tensor(QUANTILES)
    return torch.maximum(q * error, (q - 1) * error).mean()


@torch.no_grad()
def neural_forecast(model, features, scale):
    raw = model(features).clamp_min(0)
    return raw.sort(dim=-1).values * scale.unsqueeze(-1)


def fit_network(values, origins, config):
    torch.manual_seed(config["seed"])
    horizon = config["horizon"]
    train_x, train_y = [], []
    for start in origins["train"]:
        features, scale = encode(values[:, :start], config["context"])
        target = torch.from_numpy(values[:, start:start + horizon])
        train_x.append(features)
        train_y.append(target / scale)
    x, y = torch.cat(train_x), torch.cat(train_y)
    validation = []
    for start in origins["validation"]:
        features, scale = encode(values[:, :start], config["context"])
        target = torch.from_numpy(values[:, start:start + horizon])
        validation.append((features, scale, target))

    model = make_network(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    best_loss = float("inf")
    log = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x)).split(config["batch_size"]):
            optimizer.zero_grad()
            loss = pinball(y[batch], model(x[batch]))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        model.eval()
        score = np.mean([
            pinball(target, neural_forecast(model, features, scale)).item()
            for features, scale, target in validation
        ])
        log.append((epoch, total / len(x), score))
        if score < best_loss:
            best_loss = score
            best_weights = deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return model, pd.DataFrame(log, columns=["Эпоха", "Train (норм.)", "Validation (шт.)"])


def rolling_forecast(panel, groups, model, starts, config):
    values = panel.to_numpy().T
    horizon = config["horizon"]
    frames = []
    for start in starts:
        history = values[:, :start]
        dates = panel.index[start:start + horizon]
        features, scale = encode(history, config["context"])
        forecasts = {
            "Seasonal naive": seasonal_naive(history, config),
            "MLP": neural_forecast(model, features, scale).numpy(),
        }
        for name, quantiles in forecasts.items():
            frame = pd.DataFrame(quantiles.reshape(-1, 3), columns=COLUMNS)
            frame["StockCode"] = np.repeat(panel.columns.to_numpy(), horizon)
            frame["Группа"] = np.repeat(groups.to_numpy(), horizon)
            frame["Модель"] = name
            frame["История по"] = panel.index[start - 1]
            frame["Дата"] = np.tile(dates, len(panel.columns))
            frame["Факт"] = values[:, start:start + horizon].ravel()
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def compare(forecasts):
    actual = forecasts["Факт"].to_numpy()
    errors = actual[:, None] - forecasts[COLUMNS].to_numpy()
    q = np.array(QUANTILES)
    losses = np.maximum(q * errors, (q - 1) * errors)
    metrics = forecasts[["Группа", "Модель"]].copy()
    metrics["MAE"] = np.abs(errors[:, 1])
    metrics[["PB10", "PB50", "PB90"]] = losses
    metrics["Покрытие, %"] = 100 * ((errors[:, 0] >= 0) & (errors[:, 2] <= 0))
    metrics["Ширина"] = forecasts["P90"] - forecasts["P10"]
    keys = ["Группа", "Модель"]
    overall = metrics.assign(Группа="Все").groupby(keys, sort=False).mean()
    by_group = metrics.groupby(keys, sort=False).mean()
    result = pd.concat([overall, by_group])
    return result.reindex(["Все", *GROUPS], level="Группа")
