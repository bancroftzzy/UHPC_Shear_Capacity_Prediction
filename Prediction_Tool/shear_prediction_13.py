#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Predict UHPC beam shear capacity from 12 inputs and the calculated effective area.

The ensemble contains 1,000 CatBoost models trained on bootstrap samples of 409 tests.
Each model uses the same hyperparameters and predicts nominal shear strength in MPa.
The program converts each prediction to shear capacity in kN.
"""
import math
import tkinter as tk
from tkinter import ttk, messagebox
import sys

try:
    import numpy as np
    if __package__:
        from .ensemble import Ensemble, SYMBOLS
    else:
        from ensemble import Ensemble, SYMBOLS
except ImportError as error:
    if __name__ == '__main__':
        messagebox.showerror("Startup error", "Install NumPy and keep ensemble.py and the models folder next to this script.\n" + str(error))
    raise

# The model expects the effective area last. The GUI displays it third.
LABELS = [
    ("Width of the cross section", "mm"),
    ("Effective Section Height", "mm"),
    ("Shape Factor", "-"),
    ("UHPC Compressive Strength", "MPa"),
    ("UHPC Tensile Strength", "MPa"),
    ("Longitudinal Reinforcement Yield Strength", "MPa"),
    ("Longitudinal Reinforcement Ratio", "%"),
    ("Stirrup Reinforcement Ratio", "%"),
    ("Stirrup Yield Strength", "MPa"),
    ("Steel Fiber Aspect Ratio", "-"),
    ("Steel Fiber Volume Fraction", "%"),
    ("Shear Span-to-depth Ratio", "-"),
    ("Effective Section Area", "mm²"),
]
DISPLAY_ORDER = (0, 1, 12, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
# The GUI enforces these entry limits. The manifest lists the observed training ranges.
INPUT_LIMITS = {
    "b":      (0, 1000),
    "h0":     (0, 1000),
    "A_eff":  (0, 1_000_000),
    "xi":     (0, 5),
    "fc":     (50, 250),
    "ft":     (0, 25),
    "fy":     (0, 2000),
    "rho_s":  (0, 25),
    "rho_yv": (0, 5),
    "fyv":    (0, 1000),
    "lf_df":  (10, 200),
    "Vf":     (0, 5),
    "lambda": (0, 8),
}
assert set(INPUT_LIMITS) == set(SYMBOLS) and len(LABELS) == len(SYMBOLS) == 13

# Illustrative inputs for checking the interface.
DEFAULT = (180, 303, 1.0, 120, 9.0, 460, 3.91, 0.279, 400, 63.64, 1, 2.31)


def span_text(lo,hi):
    upper = "1e6" if hi == 1_000_000 else f"{hi:g}"
    return f"({lo:g}-{upper})"


def prepare_inputs(values, model):
    """Accept the 12 original values, or all 13 columns with a consistent area."""
    if len(values) not in (12, 13):
        raise ValueError("Enter 12 values in model order. The program computes the effective area.")
    a=[]
    for i, v in enumerate(values):
        try:
            x=float(v)
        except (ValueError,TypeError,OverflowError):
            raise ValueError(f"Enter a number for {LABELS[i][0]}.") from None
        if not math.isfinite(x):
            raise ValueError(f"Enter a finite number for {LABELS[i][0]}.")
        a.append(x)
    area=a[0]*a[1]
    if len(a)==13 and not math.isclose(a[12],area,rel_tol=1e-9,abs_tol=1e-6):
        raise ValueError("The effective area must equal width times effective height.")
    a=a[:12]+[area]
    if a[0] <= 0 or a[1] <= 0 or area <= 0:
        raise ValueError("Width and effective height must both be positive.")
    for i, symbol in enumerate(model.symbols):
        lo,hi=INPUT_LIMITS[symbol]
        # For beams without fibers, both the aspect ratio and the volume fraction may be zero.
        if symbol == "lf_df" and a[10] == 0 and a[9] == 0:
            continue
        if not lo <= a[i] <= hi:
            raise ValueError(f"{LABELS[i][0]} must be within {span_text(lo,hi)} {LABELS[i][1]}")
    if a[7]>0 and a[8]<=0:
        raise ValueError("Enter a positive stirrup yield strength when the stirrup ratio is positive.")
    if a[10]>0 and a[9]<=0:
        raise ValueError("Enter a positive fiber aspect ratio when the fiber volume fraction is positive.")
    return a


def predict_values(values, model):
    raw=prepare_inputs(values, model)
    nominal=model.predict_mpa(raw)
    capacity=nominal * (raw[12] / 1000.0)
    if len(capacity)!=1000 or not np.isfinite(capacity).all() or capacity.mean()<=0:
        raise ValueError("The ensemble produced an invalid prediction. Check the input values.")
    avg=float(capacity.mean())
    sd=float(capacity.std(ddof=1))
    return {'raw13':raw, 'mean_kN':avg, 'cov':sd/avg, 'sd_kN':sd,
            'mean_MPa':float(nominal.mean()), 'n_models':len(capacity)}


class UHPCBootstrapPredictionApp:
    def __init__(self, root, model=None):
        self.root = root
        self.root.title("UHPC Shear Prediction System")
        self.root.geometry("880x530")
        self.root.resizable(True, True)
        self.setup_styles()
        self.model = model if model is not None else Ensemble()
        if tuple(self.model.symbols)!=SYMBOLS or self.model.n_models!=1000:
            raise ValueError("The model files do not match the 13 expected features.")
        self.n_bootstrap = self.model.n_models
        self.feature_info = [
            (name, unit, *INPUT_LIMITS[SYMBOLS[i]])
            for i,(name,unit) in enumerate(LABELS)
        ]
        self.values = {i: tk.StringVar(master=root) for i in range(13)}
        self.last_prediction = None
        self.create_interface()
        for i in range(12):
            self.values[i].trace_add('write',self.input_changed)
        self.set_default_values()
        self.root.update_idletasks()
        # Allow room for labels and limits at the current screen and font settings.
        self.canvas.configure(width=self.input_frame.winfo_reqwidth()+6,
                              height=self.input_frame.winfo_reqheight()+4)
        self.root.update_idletasks()
        width=min(self.root.winfo_screenwidth()-30,max(880,self.root.winfo_reqwidth()+2))
        height=min(self.root.winfo_screenheight()-95,max(530,self.root.winfo_reqheight()+2))
        self.root.geometry(f"{width}x{height}")

    def setup_styles(self):
        """Set the interface theme."""
        style = ttk.Style()
        style.theme_use('clam')

        style.configure('Title.TLabel', font=('Arial', 16, 'bold'), foreground='navy')
        style.configure('Header.TLabel', font=('Arial', 12, 'bold'))
        style.configure('Feature.TLabel', font=('Arial', 10))
        style.configure('Predict.TButton', font=('Arial', 12, 'bold'))
        style.configure('Result.TLabel', font=('Arial', 14, 'bold'), foreground='red')

    def create_interface(self):
        """Build the input and output panels."""
        # Title
        title_frame = ttk.Frame(self.root)
        title_frame.pack(pady=(2,2), fill='x')

        subtitle_label = ttk.Label(title_frame, text="Prediction of shear strength in UHPC beams",
                                   font=('Arial', 12, 'italic'))
        subtitle_label.pack()

        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(padx=20, pady=10, fill='both', expand=True)

        # Input panel
        left_frame = ttk.LabelFrame(main_frame, text="Input variables", padding="10")
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))

        # Input fields
        self.create_input_fields(left_frame)

        # Results panel
        right_frame = ttk.LabelFrame(main_frame, text="Output variables", padding="10")
        right_frame.pack(side='right', fill='y', padx=(10, 0))

        # Output fields
        self.create_output_area(right_frame)

        # Predict button
        button_frame = ttk.Frame(self.root)
        button_frame.pack(pady=20)

        predict_button = ttk.Button(button_frame, text="Predict", style='Predict.TButton',
                                    command=self.predict, width=20)
        predict_button.pack()

    def create_input_fields(self, parent):
        """Create input fields."""
        self.entries = {}

        canvas = self.canvas = tk.Canvas(parent)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = self.input_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        for i in DISPLAY_ORDER:
            english_name, unit, min_val, max_val = self.feature_info[i]
            row_frame = ttk.Frame(scrollable_frame)
            row_frame.pack(fill='x', pady=2)

            english_label = ttk.Label(row_frame, text=english_name, style='Feature.TLabel', width=35)
            english_label.pack(side='left', padx=(0, 5))

            entry = ttk.Entry(row_frame, width=8, font=('Arial', 10), textvariable=self.values[i])
            if i == 12:
                entry.configure(state='readonly', takefocus=False)
            entry.pack(side='left', padx=(0, 0))
            self.entries[i] = entry

            unit_label = ttk.Label(row_frame, text=unit, style='Feature.TLabel', width=5)
            unit_label.pack(side='left', padx=(0, 10))

            range_label = ttk.Label(
                row_frame, text=span_text(min_val,max_val),
                font=('Arial', 8), foreground='blue'
            )
            range_label.pack(side='right')

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def create_output_area(self, parent):
        """Output fields"""
        result_frame = ttk.Frame(parent)
        result_frame.pack(fill='x', pady=10)

        self.result_var = tk.StringVar()

        self.uncertainty_var = tk.StringVar()

        mean_label = ttk.Label(result_frame, text="Predicted Value:",
                               font=('Times New Roman', 12, 'bold'))
        mean_label.pack(pady=(0, 5))

        result_entry = ttk.Entry(
            result_frame, textvariable=self.result_var,
            font=('Times New Roman', 16, 'bold'),
            state='readonly', width=15, justify='center'
        )
        result_entry.pack()

        unit_label = ttk.Label(result_frame, text="kN", font=('Times New Roman', 12))
        unit_label.pack(pady=(5, 5))

        uncertainty_label = ttk.Label(result_frame, text="Coefficient of Variation:",
                                      font=('Times New Roman', 12, 'bold'))
        uncertainty_label.pack(pady=(5, 5))

        uncertainty_entry = ttk.Entry(
            result_frame, textvariable=self.uncertainty_var,
            font=('Times New Roman', 14, 'bold'),
            state='readonly', width=15, justify='center'
        )
        uncertainty_entry.pack()

        uncertainty_unit_label = ttk.Label(result_frame, text="(σ/μ)", font=('Times New Roman', 12))
        uncertainty_unit_label.pack(pady=(5, 0))

        info_frame = ttk.Frame(parent)
        info_frame.pack(fill='x', pady=(5, 0))

        info_text = f"""Instructions:
1. Enter 12 values. The area is calculated automatically.
2. Use effective height and the ranges shown in blue.
3. Click the "Predict" button to perform prediction
4. The prediction result will be displayed on the right
Note: This system uses Bootstrap resampling (CatBoost)
to estimate prediction dispersion.
Bootstrap models per prediction: {self.n_bootstrap}"""

        info_label = ttk.Label(info_frame, text=info_text,
                               font=('Arial', 9), justify='left')
        info_label.pack(anchor='w')

    def set_default_values(self):
        for i,value in enumerate(DEFAULT):
            self.values[i].set(str(value))
        self.predict()

    def input_changed(self,*_):
        self.result_var.set("")
        self.uncertainty_var.set("")
        self.last_prediction=None
        try:
            b=float(self.values[0].get())
            h0=float(self.values[1].get())
            area=b*h0
            area_text=f"{area:.10g}" if b>0 and h0>0 and math.isfinite(area) else ""
        except (TypeError,ValueError,OverflowError):
            area_text=""
        self.values[12].set(area_text)

    def predict(self):
        try:
            # Use the full input precision to calculate the area, independent of display rounding.
            data=[self.values[i].get() for i in range(12)]
            result=predict_values(data,self.model)
        except (ValueError,ArithmeticError) as err:
            self.result_var.set("")
            self.uncertainty_var.set("")
            self.last_prediction=None
            messagebox.showwarning("Check inputs",str(err),parent=self.root)
            return
        self.last_prediction=result
        self.result_var.set(f"{result['mean_kN']:.2f}")
        self.uncertainty_var.set(f"{result['cov']:.4f}")


def main():
    root=tk.Tk()
    root.withdraw()
    try:
        form=UHPCBootstrapPredictionApp(root)
    except Exception as err:
        messagebox.showerror("Initialization error",f"Could not load the ensemble. Check the models folder.\n{err}",parent=root)
        root.destroy()
        return 1
    root.deiconify()
    root.mainloop()
    return 0

if __name__=='__main__':
    sys.exit(main())

