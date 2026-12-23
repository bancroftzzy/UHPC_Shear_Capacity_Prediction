"""Offline CatBoost #102 ensemble for previously unseen UHPC beams.

Inference depends on NumPy only. The original models were trained with CatBoost.
Call Ensemble().predict_mpa(raw13) with unscaled values in the order below.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SYMBOLS = ('b', 'h0', 'xi', 'fc', 'ft', 'fy', 'rho_s', 'rho_yv', 'fyv',
           'lf_df', 'Vf', 'lambda', 'A_eff')


class Ensemble:
    """Load the 1,000 fitted treesets once and reuse them for multiple beams."""

    def __init__(self, directory=None):
        folder = Path(directory) if directory is not None else HERE / "models"
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        path = folder / "ensemble.npz"
        check = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                check.update(block)
        if check.hexdigest() != self.manifest["sha256"]:
            raise ValueError("The ensemble file is damaged or does not match the manifest.")
        if (tuple(self.manifest["symbols"]) != SYMBOLS or
                self.manifest["version"] != 1 or self.manifest["candidate"] != 102 or
                self.manifest["n_models"] != 1000 or self.manifest["n_features"] != 13):
            raise ValueError("Unexpected model or feature order.")
        with np.load(path, allow_pickle=False) as z:
            idx = z["idx"]
            borders = z["borders"]
            leaves = z["leaf"]
            self._scale = z["scale"]
            self._bias = z["bias"]
            self._mean = z["x_mean"]
            self._std = z["x_scale"]
            self._ymean = float(z["y_mean"])
            self._ystd = float(z["y_scale"])
        self.n_models = self.manifest["n_models"]
        self.symbols = SYMBOLS
        if (idx.shape != (1000, 500, 5) or borders.shape != idx.shape or
                leaves.shape != (1000, 500, 32) or self._mean.shape != (13,) or
                self._std.shape != (13,) or not np.all(self._std > 0) or
                self._scale.shape != (1000,) or self._bias.shape != (1000,) or
                idx.max() >= 13 or self._ystd <= 0):
            raise ValueError("Unexpected tree or scaler dimensions.")
        # Each symmetric tree has up to five decisions. The first decision
        # corresponds to the least significant bit in CatBoost's leaf index.
        self._idx = np.ascontiguousarray(idx.reshape(-1, 5).T)
        self._border = np.ascontiguousarray(borders.reshape(-1, 5).T)
        self._leaves = leaves.ravel()
        self._base = np.arange(0, leaves.size, 32, dtype=np.int32)

    def predict_mpa(self, raw13):
        """Return all 1,000 nominal strength predictions in MPa for one beam.

        Use mm for lengths, MPa for material strengths and percentage points
        for ratios (2 means 2%). The final input is b*h0 in mm².
        """
        x = np.asarray(raw13, dtype=np.float64)
        if x.shape != (13,) or not np.isfinite(x).all():
            raise ValueError("Supply 13 finite numeric inputs for a single specimen.")
        if x[0] <= 0 or x[1] <= 0 or x[12] <= 0 or not np.isclose(
                x[12], x[0] * x[1], rtol=1e-9, atol=1e-6):
            raise ValueError("Effective area must equal b × h0 in mm².")
        with np.errstate(over="ignore"):
            z = ((x - self._mean) / self._std).astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError("Input values exceed the supported numeric range.")
        idx = self._base.copy()
        for bit in range(5):
            idx += (z[self._idx[bit]] > self._border[bit]).astype(np.uint8) << bit
        sums = self._leaves[idx].reshape(self.n_models, 500).sum(axis=1)
        return (sums * self._scale + self._bias) * self._ystd + self._ymean


def verify(directory=None):
    """Check the bundled model against the displayed example without starting Tk."""
    model = Ensemble(directory)
    example = [180, 303, 1.0, 120, 9.0, 460, 3.91, 0.279, 400, 63.64, 1, 2.31, 54540]
    predictions = model.predict_mpa(example) * (example[-1] / 1000)
    mean = predictions.mean()
    cov = predictions.std(ddof=1) / mean
    np.testing.assert_allclose(mean, 499.32582487316046, rtol=0, atol=1e-8)
    np.testing.assert_allclose(cov, 0.07415842656474089, rtol=0, atol=1e-10)
    print(f"Verified {model.n_models:,} models. Mean shear capacity = {mean:.2f} kN, COV = {cov:.4f}")


if __name__ == "__main__":
    verify()
