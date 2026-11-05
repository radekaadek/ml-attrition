"""Data loading and preprocessing for the IBM HR attrition dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

CSV = Path(__file__).resolve().parent.parent / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
DROP = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]  # constants / identifier


def load():
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    y = (df["Attrition"] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=["Attrition"] + DROP)
    return X, y


def cat_cols(X):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]


class Prep:
    """Standardise numerics, one-hot categoricals; remembers the column -> original-feature map."""

    def fit(self, X):
        self.cat = cat_cols(X)
        self.num = [c for c in X.columns if c not in self.cat]
        self.mu = X[self.num].mean()
        self.sd = X[self.num].std().replace(0, 1)
        self.levels = {c: sorted(X[c].unique()) for c in self.cat}
        self.names, self.groups = [], []
        for c in self.num:
            self.names.append(c); self.groups.append(c)
        for c in self.cat:
            for l in self.levels[c]:
                self.names.append(f"{c}={l}"); self.groups.append(c)
        self.groups = np.array(self.groups)
        return self

    def transform(self, X):
        parts = [((X[self.num] - self.mu) / self.sd).to_numpy(float)]
        for c in self.cat:
            parts.append(np.stack([(X[c] == l).to_numpy(float) for l in self.levels[c]], 1))
        return np.hstack(parts)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
