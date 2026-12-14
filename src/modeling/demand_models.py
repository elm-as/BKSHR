"""Seasonal naive, Poisson GLM, and LightGBM Poisson forecasts under forward refits and shuffled K-fold."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.core.bkshr_config import MODEL_NAMES, TARGETS, BkshrModelConfig
from src.core.bkshr_contracts import ForecastResults
from src.features.demand_features import build_glm_design, feature_columns, lag_column

NAIVE, GLM, LGBM = MODEL_NAMES


@dataclass(frozen=True)
class TargetData:
    """Inputs of one target: tree features, GLM design matrix, and observed counts."""

    target: str
    features: pd.DataFrame
    design: pd.DataFrame
    counts: pd.Series


def build_target_data(frame: pd.DataFrame, target: str) -> TargetData:
    """Assemble the feature matrices for one target."""
    return TargetData(target=target, features=frame[feature_columns(target)], design=build_glm_design(frame, target),
                      counts=frame[target].astype(float))


def build_lgbm_model(config: BkshrModelConfig) -> lgb.LGBMRegressor:
    """LightGBM with a Poisson objective."""
    return lgb.LGBMRegressor(
        objective="poisson", n_estimators=config.lgbm_rounds, learning_rate=config.lgbm_learning_rate,
        num_leaves=config.lgbm_num_leaves, min_child_samples=config.lgbm_min_child_samples,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=config.seed, verbose=-1,
    )


def fit_predict_glm(data: TargetData, split: tuple[np.ndarray, np.ndarray], config: BkshrModelConfig) -> np.ndarray:
    """Poisson GLM on the scaled design, fitted on the train mask and applied to the test mask."""
    train, test = split
    scaler = StandardScaler().fit(data.design[train])
    model = PoissonRegressor(alpha=config.glm_alpha, max_iter=config.glm_max_iter)
    model.fit(scaler.transform(data.design[train]), data.counts[train])
    return model.predict(scaler.transform(data.design[test]))


def fit_predict_lgbm(data: TargetData, split: tuple[np.ndarray, np.ndarray], config: BkshrModelConfig) -> np.ndarray:
    """LightGBM Poisson fitted on the train mask and applied to the test mask."""
    train, test = split
    model = build_lgbm_model(config).fit(data.features[train], data.counts[train], categorical_feature=["weathersit"])
    return model.predict(data.features[test])


def predict_all_models(data: TargetData, split: tuple[np.ndarray, np.ndarray], config: BkshrModelConfig) -> dict[str, np.ndarray]:
    """Predictions of the three models on one split."""
    test = split[1]
    return {
        NAIVE: data.features.loc[test, lag_column(data.target, 168)].to_numpy(),
        GLM: fit_predict_glm(data, split, config),
        LGBM: fit_predict_lgbm(data, split, config),
    }


def _long_predictions(tested: pd.DataFrame, target: str, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Stack one split's predictions in long format."""
    parts = [
        pd.DataFrame({"timestamp": tested["timestamp"].to_numpy(), "target": target, "model": name,
                      "actual": tested[target].to_numpy(), "prediction": np.clip(values, 0, None)})
        for name, values in predictions.items()
    ]
    return pd.concat(parts, ignore_index=True)


def forward_splits(frame: pd.DataFrame, config: BkshrModelConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window monthly refits: train on everything before the month, test on the month."""
    starts = pd.date_range(config.forward_start, config.forward_end, freq="MS")
    stamps = frame["timestamp"]
    return [((stamps < start).to_numpy(), ((stamps >= start) & (stamps < end)).to_numpy())
            for start, end in zip(starts[:-1], starts[1:])]


def random_splits(frame: pd.DataFrame, config: BkshrModelConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled K-fold over all hours, the usual but optimistic protocol."""
    folds = KFold(n_splits=config.n_random_folds, shuffle=True, random_state=config.seed)
    masks = []
    for train_idx, test_idx in folds.split(frame):
        train, test = np.zeros(len(frame), bool), np.zeros(len(frame), bool)
        train[train_idx], test[test_idx] = True, True
        masks.append((train, test))
    return masks


def run_scheme(frame: pd.DataFrame, splits: list[tuple[np.ndarray, np.ndarray]], config: BkshrModelConfig) -> pd.DataFrame:
    """All targets and models over a list of splits, in long format."""
    parts = []
    for target in TARGETS:
        data = build_target_data(frame, target)
        parts += [_long_predictions(frame[split[1]], target, predict_all_models(data, split, config)) for split in splits]
    return pd.concat(parts, ignore_index=True)


def run_forecasts(frame: pd.DataFrame, config: BkshrModelConfig) -> ForecastResults:
    """Forward monthly refits and shuffled K-fold, both kept in long format."""
    return ForecastResults(forward_df=run_scheme(frame, forward_splits(frame, config), config),
                           random_df=run_scheme(frame, random_splits(frame, config), config))


def fit_full_lgbm(frame: pd.DataFrame, target: str, config: BkshrModelConfig) -> lgb.LGBMRegressor:
    """LightGBM Poisson fitted on every hour before the forward period, for what-if scenarios."""
    data = build_target_data(frame, target)
    train = (frame["timestamp"] < pd.Timestamp(config.forward_start)).to_numpy()
    return build_lgbm_model(config).fit(data.features[train], data.counts[train], categorical_feature=["weathersit"])
