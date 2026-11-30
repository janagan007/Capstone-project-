"""Case-level train/validation/test splits.

Splitting is done by FAILURE CASE, never by time step: windows from the same
case are highly correlated, so mixing them across splits would leak test
information into training (Milestone 1, Section 2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_case_split(
    cases: pd.DataFrame,
    train: float = 0.6,
    val: float = 0.2,
    test: float = 0.2,
    stratify_by: tuple[str, ...] = ("system", "fault"),
    seed: int = 42,
) -> pd.Series:
    """Return a Series (index = case_id) with values 'train' | 'val' | 'test'."""
    if abs(train + val + test - 1.0) > 1e-9:
        raise ValueError("train + val + test must equal 1")
    df = cases.set_index("case_id")
    ids = np.asarray(df.index, dtype=object)
    strata = df[list(stratify_by)].astype(str).agg("|".join, axis=1)
    strata.index = ids

    # Stratification needs >= 2 members per stratum; fall back gracefully if not.
    def _strat(s: pd.Series):
        return s if s.value_counts().min() >= 2 else None

    trval_idx, test_idx = train_test_split(
        ids, test_size=test, random_state=seed, stratify=_strat(strata)
    )
    rel_val = val / (train + val)
    train_idx, val_idx = train_test_split(
        trval_idx, test_size=rel_val, random_state=seed, stratify=_strat(strata.loc[trval_idx])
    )
    split = pd.Series("train", index=ids, name="split")
    split.loc[val_idx] = "val"
    split.loc[test_idx] = "test"
    return split


def leave_one_system_out(cases: pd.DataFrame) -> dict[str, pd.Series]:
    """For each system, train on the other systems and test on it.

    Only system-agnostic models can be evaluated this way (3-sigma, BARO-style
    ranking, and the GNN whose weights are shared across nodes). The LSTM
    autoencoder's input size depends on the number of services, so it cannot
    transfer to an unseen architecture; this is reported as a finding.
    """
    folds = {}
    for held_out in sorted(cases["system"].unique()):
        s = pd.Series("train", index=cases["case_id"].values, name="split")
        s[cases["system"].values == held_out] = "test"
        folds[held_out] = s
    return folds
