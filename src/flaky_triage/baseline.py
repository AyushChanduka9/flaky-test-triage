"""Baseline models.

Deliberately boring: the contribution of this stage is the *evaluation
protocol*, not the estimator. A strong model under a leaky split would prove
nothing, so the baselines stay simple and the protocol does the work.

``class_weight="balanced"`` is used rather than resampling. Resampling the
training set changes the base rate and would make the predicted scores
uninterpretable as probabilities -- which matters later, because the triage stage
needs calibrated probabilities to compare the cost of a rerun against the cost of
interrupting a developer.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 0


def make_baseline(name: str = "random_forest") -> BaseEstimator:
    """Build one of the named baseline estimators."""
    if name == "stratified_dummy":
        # Scores ~= prevalence. Any real model must beat this to mean anything.
        return DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)

    if name == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    if name == "hist_gbdt":
        # No class_weight parameter; class_weight is handled via sample weights
        # upstream if needed. Included for a non-bagged comparison.
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"unknown baseline {name!r}; choose from {sorted(BASELINES)}")


BASELINES = ("stratified_dummy", "logistic", "random_forest", "hist_gbdt")
