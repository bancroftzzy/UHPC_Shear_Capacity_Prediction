"""Predict nominal shear strength (MPa) and shear capacity (kN) from a UTF-8 CSV.

Run without arguments to use the desktop example. See README.pdf for inputs.
The frozen model uses the original training labels internally. CSV headers are
the short symbols in feature_names.json. Its last field is calculated here.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from catboost import CatBoostRegressor


HERE = Path(__file__).resolve().parent
EXAMPLE = [180, 303, 1.0, 120, 9.0, 460, 3.91, 0.279, 400, 63.64, 1, 2.31]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FixedCatBoost:
    def __init__(self, directory=HERE):
        directory = Path(directory)
        self.names = load_json(directory / "feature_names.json")
        self.scaling = load_json(directory / "preprocessing.json")
        model_path = directory / "catboost_model.cbm"
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != self.scaling["model_sha256"]:
            raise ValueError("The model file does not match preprocessing.json.")
        self.model = CatBoostRegressor()
        self.model.load_model(str(model_path))
        if (self.names != self.scaling["input_columns"] or
                self.model.feature_names_ != self.scaling["feature_names"]):
            raise ValueError("Inconsistent feature order in the model files.")

    def predict(self, values):
        """Return effective area, nominal strength, and capacity for a mapping of symbols to values."""
        raw = np.asarray([float(values[key]) for key in self.names[:-1]], dtype=np.float64)
        if not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError("All 12 inputs must be finite and nonnegative.")
        if np.any(raw[[0, 1, 2, 3, 11]] <= 0):
            raise ValueError("b, h0, xi, fc and lambda must be positive.")
        if raw[7] > 0 and raw[8] <= 0:
            raise ValueError("Positive stirrup reinforcement requires a yield strength.")
        if raw[10] > 0 and raw[9] <= 0:
            raise ValueError("Positive fiber volume requires a fiber aspect ratio.")
        area = float(raw[0]) * float(raw[1])
        if not np.isfinite(area):
            raise ValueError("Effective section area must be finite.")
        if "A_eff" in values:
            if not np.isclose(float(values["A_eff"]), area, rtol=1e-9, atol=1e-6):
                raise ValueError("A_eff must equal b times h0. It can be omitted.")
        x = np.append(raw, area)
        s = self.scaling
        outside = (x < s["training_min"]) | (x > s["training_max"])
        if outside.any():
            fields = ", ".join(np.asarray(self.names)[outside])
            print("Warning: outside the observed training ranges for " + fields, file=sys.stderr)
        z = (x - s["x_mean"]) / s["x_scale"]
        if not np.isfinite(z).all() or np.any(abs(z) > np.finfo(np.float32).max):
            raise ValueError("Input values exceed the supported numerical range.")
        score = float(self.model.predict(z[None, :], thread_count=1)[0])
        strength = score * s["y_scale"] + s["y_mean"]
        return area, strength, strength * area / 1000.0


def load_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        cols = reader.fieldnames or []
        if len(set(cols)) != len(cols):
            raise ValueError("Duplicate CSV column names.")
        missing = set(required) - set(cols)
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        rows = list(reader)
        if not rows or any(None in row for row in rows):
            raise ValueError("Check the number of columns and include at least one specimen.")
        return rows


def main():
    parser = argparse.ArgumentParser(description="Estimate UHPC beam shear capacity.")
    parser.add_argument("input", nargs="?", type=Path, help="CSV file, or omit for the example")
    parser.add_argument("--output", type=Path, help="Create a new results CSV instead of printing")
    args = parser.parse_args()
    model = FixedCatBoost()
    try:
        required = model.names[:-1]
        rows = load_csv(args.input, required) if args.input else [dict(zip(required, EXAMPLE))]
        results = [["id", "area_mm2", "predicted_MPa", "predicted_kN"]]
        for i, row in enumerate(rows, 1):
            try:
                area, strength, force = model.predict(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Specimen {i}: {exc}") from exc
            results.append([row.get("id", i), f"{area:.8f}", f"{strength:.8f}", f"{force:.8f}"])
        if args.output:
            with args.output.open("x", encoding="utf-8-sig", newline="") as out:
                csv.writer(out).writerows(results)
        else:
            csv.writer(sys.stdout, lineterminator="\n").writerows(results)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

