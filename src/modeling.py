from __future__ import annotations

from dataclasses import dataclass
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    n_estimators: int
    max_depth: int
    learning_rate: float
    min_child_samples: int
    reg_alpha: float = 0.0
    reg_lambda: float = 0.0
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    num_leaves: int | None = None
    description: str = ""

    def resolved_num_leaves(self) -> int:
        if self.num_leaves is not None:
            return self.num_leaves
        if self.max_depth > 0:
            return 2**self.max_depth
        return 31


TRAINING_PROFILES: dict[str, TrainingProfile] = {
    "standard": TrainingProfile(
        name="standard",
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        min_child_samples=20,
        description="Balanced baseline for predictive accuracy and manageable trees.",
    ),
    "high_fidelity": TrainingProfile(
        name="high_fidelity",
        n_estimators=600,
        max_depth=8,
        learning_rate=0.03,
        min_child_samples=5,
        description="Higher-capacity teacher for noiseless formula data.",
    ),
    "extractable": TrainingProfile(
        name="extractable",
        n_estimators=160,
        max_depth=3,
        learning_rate=0.05,
        min_child_samples=30,
        reg_lambda=1.0,
        num_leaves=8,
        description="Shallower model designed to improve symbolic recoverability.",
    ),
}


@dataclass(frozen=True)
class TrainingResult:
    model: lgb.LGBMRegressor
    profile: TrainingProfile
    rmse: float
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    y_pred: np.ndarray


def predict_model(model: lgb.LGBMRegressor, X: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names.*",
            category=UserWarning,
        )
        return np.asarray(model.predict(X), dtype=float)


def train_lightgbm(
    X: np.ndarray,
    y: np.ndarray,
    *,
    profile: str = "standard",
    n_estimators: int | None = None,
    max_depth: int | None = None,
    learning_rate: float | None = None,
    test_size: float = 0.2,
    seed: int = 42,
) -> TrainingResult:
    training_profile = get_training_profile(profile)
    resolved_n_estimators = n_estimators or training_profile.n_estimators
    resolved_max_depth = max_depth if max_depth is not None else training_profile.max_depth
    resolved_learning_rate = learning_rate or training_profile.learning_rate
    resolved_num_leaves = (
        2**resolved_max_depth
        if resolved_max_depth > 0 and training_profile.num_leaves is None
        else training_profile.resolved_num_leaves()
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    model = lgb.LGBMRegressor(
        n_estimators=resolved_n_estimators,
        max_depth=resolved_max_depth,
        num_leaves=resolved_num_leaves,
        learning_rate=resolved_learning_rate,
        min_child_samples=training_profile.min_child_samples,
        reg_alpha=training_profile.reg_alpha,
        reg_lambda=training_profile.reg_lambda,
        subsample=training_profile.subsample,
        colsample_bytree=training_profile.colsample_bytree,
        random_state=seed,
        verbosity=-1,
    )
    model.fit(X_train, y_train)

    y_pred = predict_model(model, X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    return TrainingResult(
        model=model,
        profile=TrainingProfile(
            name=training_profile.name,
            n_estimators=resolved_n_estimators,
            max_depth=resolved_max_depth,
            learning_rate=resolved_learning_rate,
            min_child_samples=training_profile.min_child_samples,
            reg_alpha=training_profile.reg_alpha,
            reg_lambda=training_profile.reg_lambda,
            subsample=training_profile.subsample,
            colsample_bytree=training_profile.colsample_bytree,
            num_leaves=resolved_num_leaves,
            description=training_profile.description,
        ),
        rmse=rmse,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
    )


def get_training_profile(name: str) -> TrainingProfile:
    try:
        return TRAINING_PROFILES[name]
    except KeyError as error:
        valid = ", ".join(sorted(TRAINING_PROFILES))
        raise ValueError(f"Unknown training profile {name!r}. Valid profiles: {valid}") from error
