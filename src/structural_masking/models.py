"""Small surrogate model families used in the structural-masking release."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge


@dataclass
class MeanPredictor:
    mean_: float = 0.0

    def fit(self, x, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.mean_, dtype=float)


class TorchMLPRegressor:
    """Tiny two-hidden-layer MLP matching the paper-facing capacity ablation."""

    def __init__(self, hidden_dim: int = 8, seed: int = 20260510, epochs: int = 300, learning_rate: float = 0.01):
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.model_ = None
        self.x_mean_ = None
        self.x_std_ = None
        self.y_mean_ = 0.0
        self.y_std_ = 1.0

    def fit(self, x, y):
        import torch

        torch.manual_seed(self.seed)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.x_mean_ = x.mean(axis=0)
        self.x_std_ = x.std(axis=0)
        self.x_std_[self.x_std_ < 1e-12] = 1.0
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) if float(y.std()) > 1e-12 else 1.0
        xs = (x - self.x_mean_) / self.x_std_
        ys = (y - self.y_mean_) / self.y_std_

        xt = torch.tensor(xs, dtype=torch.float32)
        yt = torch.tensor(ys, dtype=torch.float32).view(-1, 1)
        self.model_ = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, 1),
        )
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        loss_fn = torch.nn.MSELoss()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(self.model_(xt), yt)
            loss.backward()
            opt.step()
        return self

    def predict(self, x):
        import torch

        if self.model_ is None:
            raise RuntimeError("Model has not been fit.")
        x = np.asarray(x, dtype=float)
        xs = (x - self.x_mean_) / self.x_std_
        with torch.no_grad():
            pred = self.model_(torch.tensor(xs, dtype=torch.float32)).numpy().reshape(-1)
        return pred * self.y_std_ + self.y_mean_

    @property
    def parameter_count(self) -> int:
        if self.model_ is None:
            return (0)
        return int(sum(p.numel() for p in self.model_.parameters()))


def make_model(model_name: str, seed: int = 20260510):
    if model_name == "mean_baseline":
        return MeanPredictor()
    if model_name == "ridge_regression":
        return Ridge(alpha=1.0)
    if model_name == "random_forest":
        return RandomForestRegressor(n_estimators=300, random_state=seed, min_samples_leaf=2)
    if model_name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=300, random_state=seed, min_samples_leaf=2)
    if model_name == "gradient_boosting":
        return HistGradientBoostingRegressor(random_state=seed, learning_rate=0.05, max_depth=3, max_iter=300, min_samples_leaf=2)
    if model_name == "posthoc_masked_mlp_8":
        return TorchMLPRegressor(hidden_dim=8, seed=seed)
    if model_name == "posthoc_masked_mlp_16":
        return TorchMLPRegressor(hidden_dim=16, seed=seed)
    raise ValueError(f"Unknown model name: {model_name}")


def model_complexity(model) -> int:
    if isinstance(model, MeanPredictor):
        return 1
    if isinstance(model, Ridge):
        return int(model.coef_.size + 1) if hasattr(model, "coef_") else 0
    if isinstance(model, TorchMLPRegressor):
        return model.parameter_count
    if hasattr(model, "estimators_"):
        return int(sum(est.tree_.node_count for est in model.estimators_))
    if hasattr(model, "n_iter_"):
        return int(model.n_iter_)
    return 0


MODEL_NAMES = [
    "mean_baseline",
    "ridge_regression",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "posthoc_masked_mlp_8",
    "posthoc_masked_mlp_16",
]

