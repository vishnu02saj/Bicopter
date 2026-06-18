import pandas as pd
import torch
import numpy as np


class PropellerGeometry:
    def __init__(self, filename, Nr=40, device="cpu"):
        self.filename = filename
        self.Nr = Nr
        self.device = device

        self._read_file()
        self._convert_units()
        self._build_interpolated_geometry()
        self._to_torch()

    def _read_file(self):
        columns = [
        "station","chord","pitch_quoted","pitch_lete","pitch_prather",
        "sweep","rake","thickness_ratio","twist","max_thick",
        "cross_section","zhigh","cgy","cgz"
        ]
        
        df = pd.read_csv(
            self.filename,
            sep=r"\s+",
            skiprows=2,
            names=columns,
            header=None
        )

        self.r_raw = df["station"].to_numpy()
        self.chord_raw = df["chord"].to_numpy()
        self.twist_raw = df["twist"].to_numpy()

    def _convert_units(self):
        factor_len = 0.0254

        self.r_raw = self.r_raw * factor_len
        self.chord_raw = self.chord_raw * factor_len
        self.twist_raw = np.deg2rad(self.twist_raw)

    def _build_interpolated_geometry(self):

        self.R = np.max(self.r_raw)
        r_new = np.linspace(self.r_raw.min(), self.R, self.Nr)
        chord_new = np.interp(r_new, self.r_raw, self.chord_raw)
        twist_new = np.interp(r_new, self.r_raw, self.twist_raw)

        self.r = r_new
        self.chord = chord_new
        self.twist = twist_new

        self.dr = np.gradient(self.r)    

    def _to_torch(self):
        self.r = torch.tensor(self.r, dtype=torch.float32, device=self.device)
        self.chord = torch.tensor(self.chord, dtype=torch.float32, device=self.device)
        self.twist = torch.tensor(self.twist, dtype=torch.float32, device=self.device)

        self.R = torch.max(self.r)

    @property
    def r_bar(self):
        return self.r / self.R

    @property
    def c_bar(self):
        return self.chord / self.R

    def info(self):
        print("Propeller geometry loaded:")
        print(f"File: {self.filename}")
        print(f"Radial stations: {len(self.r)}")
        print(f"Radius (m): {self.R:.4f}")