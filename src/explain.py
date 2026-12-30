"""Accumulate row-aligned additive effects across the prediction ensemble."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch


class ContributionExport:
    def __init__(self, frame, mask, factors, data, dates, tickers):
        selected = mask.copy()
        date, ticker = data["date_column"], data["ticker_column"]
        if dates:
            selected &= frame[date].isin(dates).to_numpy()
        if tickers:
            selected &= frame[ticker].astype(str).isin(tickers).to_numpy()
        self.rows = np.flatnonzero(selected)
        self.keys = frame.loc[selected, [date, ticker]].reset_index(drop=True)
        self.effects = np.zeros((len(self.rows), len(factors)), dtype=np.float64)
        self.factors = factors
        self.count = 0
        self.bias = 0.0

    def add(self, model, x):
        model.network.eval()
        with torch.no_grad():
            for start in range(0, len(self.rows), 2048):
                rows = self.rows[start:start + 2048]
                batch = torch.as_tensor(x[rows], device=model.device)
                self.effects[start:start + len(rows)] += model.network.factor_contributions(batch).cpu().numpy()
            self.bias += model.network.bias.item()
        self.count += 1

    def write(self, directory: Path, signal):
        directory.mkdir(parents=True, exist_ok=True)
        effects = self.effects / self.count
        keys = list(self.keys.columns)
        breakdown = self.keys.merge(signal, on=keys, how="left", validate="one_to_one")
        breakdown["bias"] = self.bias / self.count
        breakdown["contribution_sum"] = effects.sum(axis=1)
        np.testing.assert_allclose(breakdown.bias + breakdown.contribution_sum,
                                   breakdown.prediction, atol=1e-5, rtol=1e-5)
        breakdown.to_parquet(directory / "prediction_breakdown.parquet", index=False)
        table = self.keys.iloc[np.repeat(np.arange(len(self.keys)), len(self.factors))].copy()
        table["factor"] = np.tile(self.factors, len(self.keys))
        table["contribution"] = effects.ravel()
        table.to_parquet(directory / "factor_contributions.parquet", index=False)
