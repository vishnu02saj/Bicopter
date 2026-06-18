import pandas as pd
import torch
from scipy.interpolate import interp1d


class AirfoilData:
    def __init__(self, filename, device="cpu"):
        self.filename = filename
        self.device = device

        self._read_file()
        self._build_interpolator()

    def _read_file(self):
        columns = ["alpha", "cl", "cd", "cdp", "cm", "Top_Xtr", "Bot_Xtr"]

        df = pd.read_csv(
            self.filename,
            sep=r"\s+",
            skiprows=2,
            names=columns,
            header=None
        )
        df_low = df[["alpha", "cl", "cd", "cm"]]

        df_high_pos = pd.read_csv(
            "aero/airfoils/high_aoa.dat",
            sep=r"\s+",
            names=["alpha", "cl", "cd", "cm"],
            header=None
        )

        df_high_neg = df_high_pos.copy()
        df_high_neg["alpha"] = -df_high_neg["alpha"]
        df_high_neg["cl"] = -df_high_neg["cl"]
        df_high_neg["cm"] = -df_high_neg["cm"]

        df = pd.concat([df_high_neg, df_low, df_high_pos])

        df = df.sort_values("alpha")
        df = df.drop_duplicates("alpha")

        self.alpha = df["alpha"].to_numpy()
        self.cl = df["cl"].to_numpy()
        self.cd = df["cd"].to_numpy()
        self.cm = df["cm"].to_numpy()

    def _build_interpolator(self):
        self.cl_interp = interp1d(self.alpha, self.cl, kind="linear", 
                                  fill_value="extrapolate", assume_sorted=True)
        self.cd_interp = interp1d(self.alpha, self.cd, kind="linear", 
                                  fill_value="extrapolate", assume_sorted=True)
        self.cm_interp = interp1d(self.alpha, self.cm, kind="linear", 
                                  fill_value="extrapolate", assume_sorted=True) 

    def get_coefficients(self, alpha_query):
        alpha_query = torch.as_tensor(alpha_query)
        alpha_np = alpha_query.cpu().numpy()

        cl = self.cl_interp(alpha_np)
        cd = self.cd_interp(alpha_np)
        cm = self.cm_interp(alpha_np)

        cl = torch.from_numpy(cl).to(self.device).float()
        cd = torch.from_numpy(cd).to(self.device).float()
        cm = torch.from_numpy(cm).to(self.device).float()

        return cl, cd, cm