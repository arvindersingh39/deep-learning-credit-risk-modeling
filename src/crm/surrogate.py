"""Input/target transforms and the surrogate network, shared by notebooks 03-05."""

import json

import numpy as np
import torch
from torch import nn

from crm.style import DATA, PARAMS

ROOT_MODELS = DATA.parent / "models"
S_MIN = 1e-6  # smooth floor of the log-spread target (0.01 bp), M6

_cfg = json.loads((DATA / "samples" / "box.json").read_text())
L_MAX = _cfg["l_max"]
M_G = np.array(_cfg["x_standardization"]["m_g"])
S_G = np.array(_cfg["x_standardization"]["s_g"])


def g(theta):
    """Network coordinates g(theta) for rows (L, sigma_a, lam, mu_J, sigma_J)."""
    th = np.asarray(theta, float)
    return np.column_stack([
        np.log(th[:, 0] / (L_MAX - th[:, 0])),
        np.log(th[:, 1]),
        np.log(th[:, 2]),
        np.log(-th[:, 3]),
        np.log(th[:, 4]),
    ])


def to_x(theta):
    """M5: fixed standardization with the moments of U_B, identical for every sampling."""
    return (g(theta) - M_G) / S_G


def log_spread(s):
    """M6 target before scaling: ln(s + s_min)."""
    return np.log(np.asarray(s, float) + S_MIN)


def from_log_spread(z):
    return np.exp(z) - S_MIN


class Surrogate(nn.Module):
    """MLP from 5 standardized inputs to 5 standardized log spreads, SiLU activations (M8)."""

    def __init__(self, hidden=(100, 100)):
        super().__init__()
        layers, d = [], len(PARAMS)
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, 5))
        self.net = nn.Sequential(*layers)
        self.hidden = tuple(hidden)
        self.register_buffer("y_mean", torch.tensor(0.0))
        self.register_buffer("y_scale", torch.tensor(1.0))

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def spreads(self, theta):
        """Predicted spreads (n x 5) for parameter rows theta, in natural units."""
        x = torch.as_tensor(to_x(theta), dtype=torch.float32)
        y = self(x).double() * self.y_scale + self.y_mean
        return from_log_spread(y.numpy())


def save_model(model, name, extra=None):
    ROOT_MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "hidden": model.hidden, "extra": extra or {}}, ROOT_MODELS / f"{name}.pt")


def load_model(name):
    ckpt = torch.load(ROOT_MODELS / f"{name}.pt", weights_only=False)
    model = Surrogate(ckpt["hidden"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["extra"]
