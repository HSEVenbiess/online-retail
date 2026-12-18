"""Глобальный прогноз с недельным уровнем и поправкой на день недели."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn

from probabilistic import encode, seasonal_naive


class WeeklyMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        first, second = config["hidden"]
        self.encoder = nn.Sequential(
            nn.Linear(config["context"] + 2, first), nn.ReLU(),
            nn.Linear(first, second), nn.ReLU(),
        )
        self.level = nn.Sequential(nn.Linear(second, config["horizon"] // 7), nn.Softplus())
        self.weekday = nn.Sequential(nn.Linear(second, 7), nn.Softmax(dim=1))

    def forward(self, features):
        code = self.encoder(features)
        level = self.level(code).unsqueeze(-1)
        profile = 7 * self.weekday(code).unsqueeze(1)
        forecast = level * profile
        adjustment = level * (profile - 1)
        return forecast.flatten(1), level.expand_as(forecast).flatten(1), adjustment.flatten(1)


def make_windows(values, starts, config):
    inputs, scales, targets = [], [], []
    for start in starts:
        features, scale = encode(values[:, :start], config["context"])
        inputs.append(features)
        scales.append(scale)
        targets.append(torch.from_numpy(values[:, start:start + config["horizon"]]))
    return torch.cat(inputs), torch.cat(scales), torch.cat(targets)


def fit_components(values, origins, config):
    torch.manual_seed(config["seed"])
    x, scale, y = make_windows(values, origins["train"], config)
    y = y / scale
    val_x, val_scale, val_y = make_windows(values, origins["validation"], config)
    model = WeeklyMLP(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    log = []
    best = float("inf")
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_error = 0.0
        for batch in torch.randperm(len(x)).split(config["batch_size"]):
            optimizer.zero_grad()
            prediction, _, _ = model(x[batch])
            loss = nn.functional.smooth_l1_loss(prediction, y[batch], beta=config["beta"])
            loss.backward()
            optimizer.step()
            train_error += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            validation = (model(val_x)[0] * val_scale - val_y).abs().mean().item()
        log.append((epoch, train_error / len(x), validation))
        if validation < best:
            best = validation
            best_weights = deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return model, pd.DataFrame(log, columns=["Эпоха", "Train (норм.)", "Validation (шт.)"])


@torch.no_grad()
def predict_components(model, history, config):
    features, scale = encode(history, config["context"])
    return [(part * scale).numpy() for part in model(features)]


def backtest(panel, groups, origins, model, config):
    horizon = config["horizon"]
    values = panel.to_numpy().T
    frames = []
    for start in origins["test"]:
        history = values[:, :start]
        forecast, level, weekday = predict_components(model, history, config)
        baseline = seasonal_naive(history, config)[:, :, 1]
        dates = panel.index[start:start + horizon]
        frames.append(pd.DataFrame({
            "StockCode": np.repeat(panel.columns.to_numpy(), horizon),
            "Группа": np.repeat(groups.to_numpy(), horizon),
            "Начало": dates[0],
            "Дата": np.tile(dates, len(groups)),
            "Шаг": np.tile(np.arange(1, horizon + 1), len(groups)),
            "Факт": values[:, start:start + horizon].ravel(),
            "Бейзлайн": baseline.ravel(),
            "Уровень": level.ravel(),
            "Поправка": weekday.ravel(),
            "Сеть": forecast.ravel(),
        }))
    return pd.concat(frames, ignore_index=True)


def errors_by_item(predictions, train):
    scale = train.diff(7).abs().mean()
    assert scale.gt(0).all()
    errors = predictions[["StockCode", "Группа", "Шаг"]].copy()
    for model in ["Бейзлайн", "Сеть"]:
        errors[f"MAE {model}"] = (predictions["Факт"] - predictions[model]).abs()
        errors[f"MASE {model}"] = errors[f"MAE {model}"] / errors["StockCode"].map(scale)
    measures = ["MAE Бейзлайн", "MAE Сеть", "MASE Бейзлайн", "MASE Сеть"]
    by_item = errors.groupby(["Группа", "StockCode"])[measures].mean()
    by_step = errors.groupby("Шаг")[measures].mean()
    return by_item, by_step
