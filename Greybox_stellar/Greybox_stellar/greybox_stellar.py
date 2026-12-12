#!/usr/bin/env python3
"""
Grey-box stellar classification
===============================

  WHITE BOX  Hertzsprung-Russell (HR) diagram physics. Nothing here is learned:
             colour -> Teff, absolute magnitude -> luminosity, position relative to
             the main sequence -> luminosity class, Teff -> spectral-type prior.
  BLACK BOX  A 1-D convolutional neural network (CNN) that reads the spectrum.
  GREY BOX   The two are fused in three places:
               1. physics features are fed into the CNN's classification head,
               2. the physics prior is added to the CNN logits with a learned weight,
               3. a physics-consistency term is added to the training loss.

Output per star: spectral type (O B A F G K M) from the grey-box model, and a
luminosity class (I, III, V, WD) from the HR diagram, e.g. "K III".

Run
  python greybox_stellar.py                                          # built-in simulated stars
  python greybox_stellar.py --npz synthetic_stars.npz                # .npz with flux, teff, lum, ...
  python greybox_stellar.py --catalog stars.csv --spectra flux.npy   # CSV + spectra

Requires: numpy, scipy, scikit-learn, matplotlib, torch (+ pandas for --catalog)
"""
import argparse
import copy
import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 0. CONFIGURATION AND CONSTANTS
# =============================================================================
@dataclass
class Config:
    n_stars: int = 8000           # synthetic demo only
    n_pix: int = 1024             # spectrum length (pixels)
    wl_min: float = 3800.0        # Angstrom
    wl_max: float = 9000.0
    val_frac: float = 0.15
    test_frac: float = 0.15
    batch_size: int = 128
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6             # early stopping on validation loss
    lambda_phys: float = 0.1      # weight of the physics-consistency loss
    sigma_bv: float = 0.03        # assumed B-V uncertainty (mag)
    ebv_prior_mean: float = 0.08  # typical E(B-V) of the sample when no dust map is given
    seed: int = 42
    out_dir: str = "outputs"
    sigma_log_teff: float = 0.02  # assumed Teff uncertainty (dex) when Teff is given directly


SPECTRAL_CLASSES = ["O", "B", "A", "F", "G", "K", "M"]
# Class i spans T_EDGES[i+1] .. T_EDGES[i] (Kelvin)
T_EDGES = np.array([50000, 30000, 10000, 7500, 6000, 5200, 3700, 2400], dtype=float)
LUM_CLASSES = ["I", "III", "V", "WD"]   # supergiant, giant, main sequence, white dwarf
T_SUN = 5772.0                          # K
MBOL_SUN = 4.74                         # mag
R_V = 3.1                               # A_V / E(B-V)
C2 = 1.4388e8                           # hc/k in Angstrom*K
WIEN_B = 2.897771955e7                  # Wien constant in Angstrom*K


# =============================================================================
# 1. WHITE BOX: HR-DIAGRAM PHYSICS
# =============================================================================
class HRPhysics:
    """Physical laws and empirical relations used to place a star on the HR diagram."""

    # --- colour <-> temperature: Ballesteros (2012, EPL 97, 34008) -----------
    # Blackbody-based; good for ~3500-12000 K. It saturates for hot stars, where
    # B-V barely changes with Teff. That is one place the CNN has to take over.
    @staticmethod
    def teff_from_bv(bv):
        x = 0.92 * np.clip(bv, -0.60, None)
        return 4600.0 * (1.0 / (x + 1.7) + 1.0 / (x + 0.62))

    _BV_GRID = np.linspace(-0.60, 3.5, 5000)

    @classmethod
    def bv_from_teff(cls, teff):
        t = cls.teff_from_bv(cls._BV_GRID)            # decreasing with B-V
        return np.interp(teff, t[::-1], cls._BV_GRID[::-1])

    # --- bolometric correction BC_V(Teff) --------------------------------------
    # Flower (1996) polynomials with the coefficients corrected by Torres (2010,
    # AJ 140, 1158). The fit is extrapolated below ~3000 K, so Teff is clipped there.
    @staticmethod
    def bolometric_correction(teff):
        lt = np.log10(np.clip(teff, 2900.0, 50000.0))
        c_cool = [-0.190537291496456e5, 0.155144866764412e5, -0.421278819301717e4,
                  0.381476328422343e3]
        c_mid = [-0.370510203809015e5, 0.385672629965804e5, -0.150651486316025e5,
                 0.261724637119416e4, -0.170623810323864e3]
        c_hot = [-0.118115450538963e6, 0.137145973583929e6, -0.636233812100225e5,
                 0.147412923562646e5, -0.170587278406872e4, 0.788731721804990e2]
        poly = lambda c: sum(ci * lt ** i for i, ci in enumerate(c))
        return np.where(lt < 3.70, poly(c_cool), np.where(lt < 3.90, poly(c_mid), poly(c_hot)))

    # --- magnitudes <-> luminosity ---------------------------------------------
    @staticmethod
    def log_luminosity(abs_mag_v, teff):
        """log10(L/Lsun) from M_V: M_bol = M_V + BC,  L/Lsun = 10^(-0.4 (M_bol - M_bol,sun))."""
        m_bol = abs_mag_v + HRPhysics.bolometric_correction(teff)
        return -0.4 * (m_bol - MBOL_SUN)

    @staticmethod
    def abs_mag_from_luminosity(log_l, teff):
        return MBOL_SUN - 2.5 * log_l - HRPhysics.bolometric_correction(teff)

    @staticmethod
    def abs_mag_from_parallax(app_mag, parallax_mas):
        """Distance modulus: M = m + 5 log10(parallax[mas]) - 10."""
        return app_mag + 5.0 * np.log10(parallax_mas) - 10.0

    @staticmethod
    def radius(log_l, teff):
        """Stefan-Boltzmann, L = 4 pi R^2 sigma T^4  ->  R/Rsun = sqrt(L/Lsun) / (T/Tsun)^2."""
        return np.sqrt(10.0 ** log_l) / (teff / T_SUN) ** 2

    @staticmethod
    def wien_peak(teff):
        """Wavelength of peak blackbody emission in Angstrom."""
        return WIEN_B / teff

    # --- HR-diagram regions ------------------------------------------------------
    @staticmethod
    def log_l_main_sequence(teff):
        """Zero-age main-sequence locus, quadratic in x = log10(T/Tsun).
        Anchored to the Sun (x=0, logL=0), O5 V (42000 K, logL~5.5) and M5 V (3000 K, logL~-2.5)."""
        x = np.log10(teff / T_SUN)
        return 8.20 * x - 2.11 * x ** 2

    @staticmethod
    def luminosity_class(log_l, delta_ms):
        """Rule-based HR regions from the height above the main sequence (delta_ms, dex)."""
        out = np.full(len(log_l), 2)                       # V  main sequence
        out[delta_ms < -2.0] = 3                           # WD far below the main sequence
        above = delta_ms > 0.8
        out[above & (log_l >= 3.5)] = 0                    # I   supergiant
        out[above & (log_l < 3.5)] = 1                     # III giant
        return out

    @classmethod
    def sigma_log_teff(cls, bv, sigma_bv):
        """Propagate the colour uncertainty into log Teff (numerical derivative),
        plus 0.015 dex intrinsic scatter of the colour-Teff relation."""
        h = 0.01
        dlogt = np.abs(np.log10(cls.teff_from_bv(bv + h)) - np.log10(cls.teff_from_bv(bv - h))) / (2 * h)
        return np.sqrt((dlogt * sigma_bv) ** 2 + 0.015 ** 2)

    @staticmethod
    def spectral_prior(log_teff, sigma_log_teff):
        """P(class | photometric Teff): probability that the true log Teff falls in each
        class's temperature bin, given a Gaussian uncertainty."""
        edges = np.log10(T_EDGES)
        hi, lo = edges[:-1].copy(), edges[1:].copy()
        hi[0], lo[-1] = np.inf, -np.inf                    # open-ended O and M bins
        z_hi = (hi[None, :] - log_teff[:, None]) / sigma_log_teff[:, None]
        z_lo = (lo[None, :] - log_teff[:, None]) / sigma_log_teff[:, None]
        return norm.cdf(z_hi) - norm.cdf(z_lo)

    @classmethod
    def measure(cls, bv, abs_mag_v, ebv=None, sigma_bv=0.03, ebv_prior_mean=0.0, floor=1e-3):
        """Everything the white box knows about a star, from photometry alone.

        Dust: interstellar reddening makes stars look cooler (redder B-V) and fainter.
        - ebv given (per-star E(B-V) from a dust map): de-redden exactly.
        - otherwise: average the spectral-type prior over an exponential reddening
          distribution with mean ebv_prior_mean (0 = ignore dust).
        `floor` keeps the prior from ruling any class out completely, so the CNN
        can still overrule it."""
        bv = np.asarray(bv, float)
        mv = np.asarray(abs_mag_v, float)
        if ebv is not None:
            shifts, weights = [np.asarray(ebv, float)], np.ones(1)
        elif ebv_prior_mean > 0:
            shifts = list(np.linspace(0, 5 * ebv_prior_mean, 25))
            weights = np.exp(-np.array(shifts) / ebv_prior_mean)
            weights /= weights.sum()
        else:
            shifts, weights = [0.0], np.ones(1)

        prior = 0.0
        for e, w in zip(shifts, weights):
            bv_e = bv - e
            prior = prior + w * cls.spectral_prior(np.log10(cls.teff_from_bv(bv_e)),
                                                   cls.sigma_log_teff(bv_e, sigma_bv))
        prior = np.clip(prior, floor, None)
        prior /= prior.sum(1, keepdims=True)

        e_mean = sum(w * e for e, w in zip(shifts, weights))      # point estimate
        bv0, mv0 = bv - e_mean, mv - R_V * e_mean
        teff = cls.teff_from_bv(bv0)
        log_l = cls.log_luminosity(mv0, teff)
        return cls._summary(teff, cls.sigma_log_teff(bv0, sigma_bv), log_l, prior)

    @classmethod
    def measure_direct(cls, teff, lum, sigma_log_teff=0.02, floor=1e-3):
        """White box when the catalogue already gives Teff [K] and L [L/Lsun]
        (e.g. from a survey pipeline): no colour, bolometric-correction or dust steps."""
        teff = np.asarray(teff, float)
        log_l = np.log10(np.asarray(lum, float))
        sigma = np.full(len(teff), sigma_log_teff)
        prior = np.clip(cls.spectral_prior(np.log10(teff), sigma), floor, None)
        prior /= prior.sum(1, keepdims=True)
        return cls._summary(teff, sigma, log_l, prior)

    @classmethod
    def _summary(cls, teff, sigma_log_teff, log_l, prior):
        delta_ms = log_l - cls.log_l_main_sequence(teff)
        return dict(teff=teff, log_teff=np.log10(teff), sigma_log_teff=sigma_log_teff,
                    log_l=log_l, delta_ms=delta_ms, radius=cls.radius(log_l, teff),
                    lum_class=cls.luminosity_class(log_l, delta_ms),
                    log_prior=np.log(prior))


# =============================================================================
# 2. DATA
# =============================================================================
# 2a. Your own data ------------------------------------------------------------
def load_catalog(catalog_csv, spectra_npy):
    """
    catalog_csv : one row per star with columns
                  spectral_class  (e.g. 'G2V' -> only the first letter is used)
                  bv              (B-V colour, mag)
                  abs_mag         (absolute V magnitude)  OR  app_mag + parallax_mas
                  ebv             (optional: E(B-V) from a dust map)
    spectra_npy : array (N, n_pix), fluxes on a common rest-frame wavelength grid,
                  same row order as the CSV.
    Good public sources: SDSS / LAMOST spectra, Gaia DR3 photometry + parallaxes
    (Gaia XP sampled spectra also work as CNN input; convert BP-RP to B-V or swap
    the colour-Teff relation in HRPhysics for a BP-RP one).
    """
    import pandas as pd
    df = pd.read_csv(catalog_csv)
    if "abs_mag" not in df:
        df["abs_mag"] = HRPhysics.abs_mag_from_parallax(df["app_mag"], df["parallax_mas"])
    lookup = {c: i for i, c in enumerate(SPECTRAL_CLASSES)}
    y = df["spectral_class"].str.strip().str[0].str.upper().map(lookup)
    keep = y.notna().values
    flux = np.load(spectra_npy)[keep].astype(np.float32)
    flux /= np.median(flux, axis=1, keepdims=True)
    df = df[keep]
    return dict(flux=flux, bv=df["bv"].values, abs_mag=df["abs_mag"].values,
                ebv=df["ebv"].values if "ebv" in df else None,
                y=y[keep].astype(int).values, wl=None)


def load_npz(path):
    """
    .npz file with arrays
      flux            (N, n_pix)  spectra on a common wavelength grid
      wavelength      (n_pix,)    Angstrom (optional, used for plots)
      teff            (N,)        effective temperature, K
      lum             (N,)        luminosity, L/Lsun
      spectral_class  (N,)        0-6 = O B A F G K M
      split           (N,)        optional: 'train' / 'validation' / 'test'
      star_type       (N,)        optional: 0-5 (see STAR_TYPES), used only to score
                                  the luminosity-class rules
    """
    d = np.load(path)
    flux = d["flux"].astype(np.float32)
    flux /= np.median(flux, axis=1, keepdims=True)
    out = dict(flux=flux, wl=d["wavelength"] if "wavelength" in d.files else None,
               teff=d["teff"], lum=d["lum"], y=d["spectral_class"].astype(int))
    if "split" in d.files:
        out["split"] = d["split"].astype(str)
    if "star_type" in d.files:
        out["star_type"] = d["star_type"].astype(int)
    return out


# star_type 0-5, named as in synthetic_stars_catalogue.csv
STAR_TYPES = ["Brown dwarf", "Red dwarf", "White dwarf", "Main sequence",
              "Giant/Supergiant", "Hypergiant"]
# Which of the script's luminosity classes (I, III, V, WD) count as correct for each
# star type. "Giant/Supergiant" covers two classes, so either I or III is right.
STAR_TYPE_ALLOWED = np.array([
    # I      III    V      WD
    [False, False, True,  False],   # Brown dwarf
    [False, False, True,  False],   # Red dwarf
    [False, False, False, True ],   # White dwarf
    [False, False, True,  False],   # Main sequence
    [True,  True,  False, False],   # Giant/Supergiant
    [True,  False, False, False],   # Hypergiant
])


# 2b. Synthetic stars (so the script runs end-to-end without downloads) ---------
# (name, rest wavelengths [A], peak Teff [K], width hot side, width cool side [dex],
#  max depth, intrinsic sigma [A], gravity exponent, scales with metallicity)
LINE_FAMILIES = [
    ("He II",      [4542, 4686, 5411],             45000, 0.10, 0.07, 0.35, 5.0, 0.15, False),
    ("He I",       [4026, 4471, 5876, 6678],       20000, 0.12, 0.12, 0.30, 5.0, 0.15, False),
    ("H Balmer",   [3970, 4102, 4340, 4861, 6563],  9500, 0.30, 0.13, 0.65, 8.0, 0.15, False),
    ("Ca II H&K",  [3934, 3968],                    4500, 0.12, 0.30, 0.70, 3.0, 0.05, True),
    ("Fe/Mg/CH",   [4300, 4384, 5175, 5270, 5328],  4800, 0.08, 0.15, 0.35, 1.5, 0.05, True),
    ("Na I D",     [5893],                          3800, 0.12, 0.20, 0.40, 1.5, 0.05, True),
    ("Ca I",       [4227],                          3500, 0.10, 0.20, 0.50, 1.5, 0.05, True),
]
TIO_BANDHEADS = [4955, 5167, 5448, 6159, 7054, 7589]   # molecular bands in M stars
CLASS_FRACTIONS = [0.06, 0.12, 0.14, 0.16, 0.17, 0.18, 0.17]
SIGMA_INST = 4.0                                        # instrumental resolution, A


def planck(wl, teff):
    """Blackbody B_lambda(T), up to a constant."""
    return wl[None, :] ** -5 / np.expm1(C2 / (wl[None, :] * teff[:, None]))


def simulate_catalog(cfg, rng):
    n = cfg.n_stars
    wl = np.linspace(cfg.wl_min, cfg.wl_max, cfg.n_pix)

    # 1. spectral class, then Teff log-uniform inside that class
    y = rng.choice(len(SPECTRAL_CLASSES), n, p=CLASS_FRACTIONS)
    teff = 10 ** rng.uniform(np.log10(T_EDGES[y + 1]), np.log10(T_EDGES[y]))

    # 2. luminosity class, only where that HR region exists at this Teff
    w = np.tile([0.07, 0.15, 0.70, 0.08], (n, 1))            # I, III, V, WD
    w[teff >= 10000, 1] = 0
    w[(teff < 5000) | (teff > 40000), 3] = 0
    w /= w.sum(1, keepdims=True)
    lum = (rng.random((n, 1)) < w.cumsum(1)).argmax(1)

    # 3. luminosity by HR region
    ms = HRPhysics.log_l_main_sequence(teff)
    log_l = ms + rng.normal(0, 0.15, n)
    g = lum == 1
    log_l[g] = np.where(teff[g] < 6000, rng.uniform(1.5, 3.3, g.sum()),
                        np.minimum(ms[g] + rng.uniform(0.9, 1.6, g.sum()), 3.3))
    s = lum == 0
    log_l[s] = np.minimum(np.maximum(rng.uniform(4.0, 5.8, s.sum()), ms[s] + 0.9), 6.5)
    d = lum == 3
    log_l[d] = ms[d] - rng.uniform(3.8, 5.2, d.sum())
    log_g = np.array([1.0, 2.5, 4.4, 8.0])[lum] + rng.normal(0, 0.15, n)
    feh = rng.normal(-0.1, 0.25, n)
    ebv = rng.exponential(0.08, n)                           # interstellar reddening
    z = rng.normal(0, 50, n)[:, None] / 2.998e5              # radial velocity, v/c

    # 4. spectrum = blackbody x absorption lines x TiO bands x dust, + noise
    flux = planck(wl, teff)
    for name, lams, t_pk, w_hot, w_cool, dmax, s_int, g_exp, metal in LINE_FAMILIES:
        dx = np.log10(teff / t_pk)
        depth = dmax * np.exp(-0.5 * (dx / np.where(dx > 0, w_hot, w_cool)) ** 2)
        if metal:
            depth *= 10 ** (0.4 * feh)
        depth = np.clip(depth, 0, 0.95)[:, None]
        # pressure broadening: higher surface gravity -> broader lines
        sig = np.sqrt(SIGMA_INST ** 2 + (s_int * 10 ** (g_exp * (log_g - 4.4))) ** 2)[:, None]
        for lam0 in lams:
            flux *= 1 - depth * np.exp(-0.5 * ((wl[None, :] - lam0 * (1 + z)) / sig) ** 2)
    tio = np.clip(0.65 * np.clip((4100 - teff) / 1400, 0, 1) * 10 ** (0.2 * feh), 0, 0.9)[:, None]
    for head in TIO_BANDHEADS:
        dl = wl[None, :] - head * (1 + z)
        flux *= 1 - tio * np.where(dl >= 0, np.exp(-np.clip(dl, 0, None) / 120.0), 0.0)
    a_v = R_V * ebv
    flux *= 10 ** (-0.4 * a_v[:, None] * (5500.0 / wl[None, :]) ** 1.25)
    flux /= np.median(flux, axis=1, keepdims=True)
    snr = rng.uniform(15, 100, n)
    flux += rng.normal(0, 1, flux.shape) / snr[:, None]

    # 5. photometry as a survey would see it: reddened, dimmed and noisy
    bv_obs = HRPhysics.bv_from_teff(teff) + ebv + rng.normal(0, 0.02, n)
    mv_obs = HRPhysics.abs_mag_from_luminosity(log_l, teff) + a_v + rng.normal(0, 0.10, n)

    return dict(flux=flux.astype(np.float32), wl=wl, bv=bv_obs, abs_mag=mv_obs, ebv=None,
                y=y, lum_true=lum, teff_true=teff, log_l_true=log_l)


# 2c. Physics features + train / validation / test split ------------------------
def prepare_datasets(data, cfg):
    if "teff" in data:                      # catalogue gives Teff and L directly
        phys = HRPhysics.measure_direct(data["teff"], data["lum"], cfg.sigma_log_teff)
    else:                                   # derive them from colour and magnitude
        phys = HRPhysics.measure(data["bv"], data["abs_mag"], data.get("ebv"),
                                 cfg.sigma_bv, cfg.ebv_prior_mean)
    y = data["y"]
    feats = np.stack([phys["log_teff"], phys["log_l"], phys["delta_ms"],
                      phys["sigma_log_teff"]], 1)

    if "split" in data:                     # use the split that came with the data
        s = data["split"]
        tr, va, te = (np.where(np.isin(s, names))[0] for names in
                      (["train"], ["validation", "val"], ["test"]))
    else:                                   # stratified random 70 / 15 / 15
        idx = np.arange(len(y))
        counts = np.bincount(y)
        strat = y if counts[counts > 0].min() >= 7 else None
        if strat is None:
            print("Some class has fewer than 7 stars: using an unstratified random split")
        tr, tmp = train_test_split(idx, test_size=cfg.val_frac + cfg.test_frac,
                                   stratify=strat, random_state=cfg.seed)
        va, te = train_test_split(tmp, test_size=cfg.test_frac / (cfg.val_frac + cfg.test_frac),
                                  stratify=None if strat is None else y[tmp], random_state=cfg.seed)

    mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-8      # fit on TRAIN only
    feats = ((feats - mu) / sd).astype(np.float32)
    spec = (data["flux"] - 1.0)[:, None, :].astype(np.float32)   # (N, 1, n_pix)
    log_prior = phys["log_prior"].astype(np.float32)

    def make(i, shuffle):
        ds = TensorDataset(torch.from_numpy(spec[i]), torch.from_numpy(feats[i]),
                           torch.from_numpy(log_prior[i]), torch.from_numpy(y[i]).long())
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle)

    loaders = dict(train=make(tr, True), val=make(va, False), test=make(te, False))
    counts = np.bincount(y[tr], minlength=len(SPECTRAL_CLASSES))
    class_w = torch.tensor(len(tr) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
    return loaders, dict(train=tr, val=va, test=te), phys, class_w, (mu, sd)


# =============================================================================
# 3. BLACK BOX: 1-D CNN ON THE SPECTRUM   +   4. GREY-BOX FUSION
# =============================================================================
def conv_block(c_in, c_out, k):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2),
                         nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))


class SpectrumCNN(nn.Module):
    """Learns line and band patterns directly from the flux array."""
    def __init__(self, emb_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(1, 16, 9), conv_block(16, 32, 7),
            conv_block(32, 64, 5), conv_block(64, 64, 3),
            nn.AdaptiveAvgPool1d(16),            # keeps coarse wavelength position
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 16, emb_dim), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class GreyBoxClassifier(nn.Module):
    """
    use_physics=False -> pure black box (CNN only).
    use_physics=True  -> logits = head([CNN(spectrum), MLP(physics features)])
                                  + alpha * log P_physics(class | Teff)
    """
    def __init__(self, n_phys, n_classes, use_physics=True):
        super().__init__()
        self.use_physics = use_physics
        self.cnn = SpectrumCNN(128)
        head_in = 128
        if use_physics:
            self.phys_mlp = nn.Sequential(nn.Linear(n_phys, 32), nn.ReLU(),
                                          nn.Linear(32, 32), nn.ReLU())
            head_in += 32
            self.alpha_raw = nn.Parameter(torch.tensor(0.5413))   # softplus(0.5413) = 1.0
        self.head = nn.Sequential(nn.Linear(head_in, 64), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, n_classes))

    @property
    def alpha(self):
        return F.softplus(self.alpha_raw) if self.use_physics else torch.tensor(0.0)

    def forward(self, spec, phys, log_prior):
        z = self.cnn(spec)
        if not self.use_physics:
            return self.head(z)
        z = torch.cat([z, self.phys_mlp(phys)], dim=1)
        return self.head(z) + self.alpha * log_prior        # CNN corrects the physics prior


def greybox_loss(logits, y, log_prior, class_w, lambda_phys):
    """Class-weighted cross-entropy + lambda * KL(physics prior || model)."""
    loss = F.cross_entropy(logits, y, weight=class_w)
    if lambda_phys > 0:
        loss = loss + lambda_phys * F.kl_div(F.log_softmax(logits, 1), log_prior,
                                             log_target=True, reduction="batchmean")
    return loss


# =============================================================================
# 5. TRAINING (train set) WITH EARLY STOPPING (validation set)
# =============================================================================
def run_epoch(model, loader, class_w, lambda_phys, opt=None):
    train = opt is not None
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for spec, phys, lp, y in loader:
            logits = model(spec, phys, lp)
            loss = greybox_loss(logits, y, lp, class_w, lambda_phys)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def train_model(model, loaders, class_w, cfg, lambda_phys, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best, best_state, wait = np.inf, None, 0
    for ep in range(1, cfg.epochs + 1):
        tl, ta = run_epoch(model, loaders["train"], class_w, lambda_phys, opt)
        vl, vaa = run_epoch(model, loaders["val"], class_w, lambda_phys)
        sched.step(vl)
        for k, v in zip(hist, [tl, ta, vl, vaa]):
            hist[k].append(v)
        print(f"[{tag}] epoch {ep:2d}  train loss {tl:.3f} acc {ta:.3f} | "
              f"val loss {vl:.3f} acc {vaa:.3f}")
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                print(f"[{tag}] early stop, best val loss {best:.3f}")
                break
    model.load_state_dict(best_state)
    return hist


# =============================================================================
# 6. TESTING (held-out test set, touched once at the end)
# =============================================================================
@torch.no_grad()
def predict_proba(model, loader):
    model.eval()
    probs, ys = [], []
    for spec, phys, lp, y in loader:
        probs.append(F.softmax(model(spec, phys, lp), 1))
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def scores(y, pred):
    return dict(accuracy=float((y == pred).mean()),
                macro_f1=float(f1_score(y, pred, average="macro")))


def stellar_label(spec_idx, lum_idx):
    s, l = SPECTRAL_CLASSES[spec_idx], LUM_CLASSES[lum_idx]
    return f"WD ({s}-type Teff)" if l == "WD" else f"{s} {l}"


# =============================================================================
# 7. FIGURES
# =============================================================================
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# ordinal hot->cool ramp (blue -> neutral -> red), echoing the stars' own colours
CLASS_COLORS = ["#0e3d7e", "#2370cd", "#6aabf1", "#a3a3a3", "#f0936b", "#d4513a", "#8f1d22"]
BLUE_SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def style_axes(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plot_hr(phys, y, idx, pred_test, out, direct=False, simulated=False):
    """direct: Teff and L came straight from the catalogue (not from colour and magnitude).
    simulated: built-in stars, whose HR regions the text labels are placed for."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    lt_lo = min(phys["log_teff"].min(), np.log10(2400)) - 0.03     # fit the data's range
    lt_hi = max(phys["log_teff"].max(), np.log10(50000)) + 0.03
    y_lo = min(-6.3, phys["log_l"].min() - 0.5)
    y_hi = max(7.0, phys["log_l"].max() + 0.8)
    lt = np.linspace(lt_lo, lt_hi, 300)
    ms = HRPhysics.log_l_main_sequence(10 ** lt)

    ax = axes[0]
    for k, c in enumerate(SPECTRAL_CLASSES):
        m = y == k
        ax.scatter(phys["log_teff"][m], phys["log_l"][m], s=4, color=CLASS_COLORS[k],
                   alpha=0.55, lw=0, label=c)
    ax.plot(lt, ms, color=INK, lw=1.5)
    ax.plot(lt, ms + 0.8, color=INK2, lw=1, ls="--")
    ax.plot(lt, ms - 2.0, color=INK2, lw=1, ls="--")
    if simulated:                                          # region names, placed for these stars
        for x0, y0, txt in [(3.62, y_hi - 0.5, "Supergiants (I)"), (3.62, 3.55, "Giants (III)"),
                            (4.45, -1.9, "White dwarfs")]:
            ax.text(x0, y0, txt, color=INK, fontsize=9)
        ax.annotate("Main sequence (V)", xy=(4.42, HRPhysics.log_l_main_sequence(10 ** 4.42)),
                    xytext=(4.66, 1.7), color=INK, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    else:                                                  # any other data: a key for the lines
        key = ax.legend(handles=[Line2D([], [], color=INK, lw=1.5, label="main-sequence line"),
                                 Line2D([], [], color=INK2, lw=1, ls="--",
                                        label="luminosity-class boundaries")],
                        frameon=False, fontsize=8, loc="center right")
        plt.setp(key.get_texts(), color=INK2)
        ax.add_artist(key)
    ax.set_ylim(y_lo, y_hi)
    ax.set_title(("HR diagram" if direct else "HR diagram from photometry")
                 + ", coloured by spectral class", loc="left", fontsize=11, color=INK)
    leg = ax.legend(title="Class", fontsize=8, title_fontsize=8, markerscale=3,
                    frameon=False, loc="lower left", ncol=7, columnspacing=0.8,
                    handletextpad=0.1)
    plt.setp(leg.get_texts(), color=INK2)

    ax = axes[1]
    te = idx["test"]
    wrong = pred_test != y[te]
    ax.scatter(phys["log_teff"][te][~wrong], phys["log_l"][te][~wrong], s=5,
               color="#c9c9c9", lw=0, label=f"correct ({(~wrong).sum()})")
    ax.scatter(phys["log_teff"][te][wrong], phys["log_l"][te][wrong], s=22,
               color=INK, edgecolor="white", lw=0.8, label=f"misclassified ({wrong.sum()})")
    ax.plot(lt, ms, color=INK2, lw=1)
    ax.set_title("Grey-box test-set predictions on the HR diagram",
                 loc="left", fontsize=11, color=INK)
    leg = ax.legend(frameon=False, fontsize=8, loc="lower left")
    plt.setp(leg.get_texts(), color=INK2)

    for ax in axes:
        style_axes(ax)
        ax.set_xlim(lt_hi, lt_lo)                          # hot on the left, by convention
        ax.set_xlabel("log Teff [K]" + ("" if direct else "  (from B-V colour)"))
    axes[0].set_ylabel("log L / Lsun" + ("" if direct else "  (from M_V + BC)"))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_spectra(data, out):
    if data.get("wl") is None:
        return
    wl, flux, y = data["wl"], data["flux"], data["y"]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for k, c in enumerate(SPECTRAL_CLASSES):
        if not (y == k).any():                             # class absent from this data set
            continue
        i = np.where(y == k)[0][0]
        off = (len(SPECTRAL_CLASSES) - 1 - k) * 1.1
        f = flux[i] / np.percentile(flux[i], 99)
        ax.plot(wl, f + off, color=CLASS_COLORS[k], lw=1)
        ax.text(wl[-1] + 40, f[-60:].mean() + off, c, color=INK, fontsize=11,
                va="center", fontweight="bold")
    top = len(SPECTRAL_CLASSES) * 1.1 + 0.15
    for lam, name in [(3934, "Ca II K"), (4340, "H gamma"), (4686, "He II"),
                      (4861, "H beta"), (5893, "Na D"), (6563, "H alpha"), (7054, "TiO")]:
        ax.axvline(lam, color=GRID, lw=0.8, zorder=0)
        ax.text(lam, top, name, rotation=90, fontsize=8, color=INK2, ha="center", va="bottom")
    style_axes(ax)
    ax.grid(False)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(wl[0], wl[-1] + 180)
    ax.set_xlabel("Wavelength [Angstrom]")
    ax.set_title("One input spectrum per class (normalised, offset)", loc="left",
                 fontsize=11, color=INK, pad=58)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_history(hists, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"Grey box": "#257de0", "Black box (CNN only)": "#f47230"}
    for name, h in hists.items():
        ep = np.arange(1, len(h["val_loss"]) + 1)
        for ax, key in zip(axes, ["loss", "acc"]):
            ax.plot(ep, h[f"train_{key}"], color=colors[name], lw=1.2, ls="--", alpha=0.7)
            ax.plot(ep, h[f"val_{key}"], color=colors[name], lw=2, label=name)
    axes[0].set_title("Loss  (solid = validation, dashed = train;\ngrey-box loss includes the physics term)",
                      loc="left", fontsize=11, color=INK)
    axes[1].set_title("Accuracy", loc="left", fontsize=11, color=INK)
    for ax in axes:
        style_axes(ax)
        ax.set_xlabel("Epoch")
    leg = axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    plt.setp(leg.get_texts(), color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(cms, out):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_SEQ)
    fig, axes = plt.subplots(1, len(cms), figsize=(5 * len(cms), 4.6))
    for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cmn[i, j] >= 0.005:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if cmn[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(SPECTRAL_CLASSES)), SPECTRAL_CLASSES)
        ax.set_yticks(range(len(SPECTRAL_CLASSES)), SPECTRAL_CLASSES)
        ax.set_xlabel("Predicted", color=INK2)
        ax.set_ylabel("True", color=INK2)
        ax.tick_params(colors=INK2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(name, loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# =============================================================================
# 8. MAIN PIPELINE
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Grey-box stellar classifier (HR diagram + CNN)")
    ap.add_argument("--npz", help=".npz with flux, teff, lum, spectral_class (+ wavelength, split, star_type)")
    ap.add_argument("--catalog", help="CSV with bv, abs_mag (or app_mag+parallax_mas), spectral_class")
    ap.add_argument("--spectra", help=".npy array (N, n_pix) of fluxes, same row order")
    ap.add_argument("--epochs", type=int, default=Config.epochs)
    ap.add_argument("--n-stars", type=int, default=Config.n_stars)
    ap.add_argument("--lambda-phys", type=float, default=Config.lambda_phys)
    ap.add_argument("--ebv-prior", type=float, default=Config.ebv_prior_mean,
                    help="mean E(B-V) assumed when the catalogue has no 'ebv' column")
    ap.add_argument("--seed", type=int, default=Config.seed)
    ap.add_argument("--out", default=Config.out_dir)
    ap.add_argument("--no-baseline", action="store_true", help="skip the CNN-only comparison")
    args = ap.parse_args()
    if bool(args.catalog) != bool(args.spectra):
        ap.error("--catalog and --spectra must be given together")

    cfg = Config(epochs=args.epochs, n_stars=args.n_stars, lambda_phys=args.lambda_phys,
                 ebv_prior_mean=args.ebv_prior, seed=args.seed, out_dir=args.out)
    os.makedirs(cfg.out_dir, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    # ---- data -------------------------------------------------------------------
    if args.npz:
        data = load_npz(args.npz)
        print(f"Loaded {len(data['y'])} stars from {args.npz}")
    elif args.catalog:
        data = load_catalog(args.catalog, args.spectra)
        print(f"Loaded {len(data['y'])} stars from {args.catalog}")
    else:
        print(f"No data file given: simulating {cfg.n_stars} stars with the built-in generator")
        data = simulate_catalog(cfg, rng)
    loaders, idx, phys, class_w, scaler = prepare_datasets(data, cfg)
    y, te = data["y"], idx["test"]
    print(f"Split: train {len(idx['train'])}, val {len(idx['val'])}, test {len(te)}")

    # ---- white box alone ----------------------------------------------------------
    results, cms, hists = {}, {}, {}
    white_pred = phys["log_prior"][te].argmax(1)
    results["white box (HR physics only)"] = scores(y[te], white_pred)
    cms["White box: HR physics only"] = confusion_matrix(y[te], white_pred, labels=range(7))

    # ---- black box alone (baseline) ----------------------------------------------
    if not args.no_baseline:
        black = GreyBoxClassifier(n_phys=4, n_classes=7, use_physics=False)
        hists["Black box (CNN only)"] = train_model(black, loaders, class_w, cfg, 0.0, "black")
        p_black, _ = predict_proba(black, loaders["test"])
        results["black box (CNN only)"] = scores(y[te], p_black.argmax(1))
        cms["Black box: CNN only"] = confusion_matrix(y[te], p_black.argmax(1), labels=range(7))

    # ---- grey box -----------------------------------------------------------------
    grey = GreyBoxClassifier(n_phys=4, n_classes=7, use_physics=True)
    hists["Grey box"] = train_model(grey, loaders, class_w, cfg, cfg.lambda_phys, "grey")
    p_grey, _ = predict_proba(grey, loaders["test"])
    grey_pred = p_grey.argmax(1)
    results["grey box (HR physics + CNN)"] = scores(y[te], grey_pred)
    cms["Grey box: physics + CNN"] = confusion_matrix(y[te], grey_pred, labels=range(7))
    print(f"Learned weight on the physics prior: alpha = {grey.alpha.item():.2f}")

    # ---- report -------------------------------------------------------------------
    print("\n=== Test set (never seen during training or model selection) ===")
    for name, r in results.items():
        print(f"{name:32s} accuracy {r['accuracy']:.3f}   macro-F1 {r['macro_f1']:.3f}")
    print("\nGrey-box classification report:")
    print(classification_report(y[te], grey_pred, labels=list(range(len(SPECTRAL_CLASSES))),
                                target_names=SPECTRAL_CLASSES, digits=3, zero_division=0))
    if "lum_true" in data:                 # built-in stars: exact luminosity class known
        lum_ok = phys["lum_class"] == data["lum_true"]
    elif "star_type" in data:              # .npz star types: see STAR_TYPE_ALLOWED
        lum_ok = STAR_TYPE_ALLOWED[data["star_type"], phys["lum_class"]]
    else:
        lum_ok = None
    if lum_ok is not None:
        lum_acc = float(lum_ok[te].mean())
        results["luminosity class from HR diagram"] = dict(accuracy=lum_acc)
        print(f"Luminosity class from HR-diagram rules: accuracy {lum_acc:.3f}")
    print("\nExample classifications (test set):")
    for i, j in enumerate(te[:8]):
        if "lum_true" in data:
            truth = stellar_label(y[j], data["lum_true"][j])
        elif "star_type" in data:
            truth = f"{SPECTRAL_CLASSES[y[j]]} ({STAR_TYPES[data['star_type'][j]]})"
        else:
            truth = SPECTRAL_CLASSES[y[j]]
        print(f"  star {j:5d}: predicted {stellar_label(grey_pred[i], phys['lum_class'][j]):18s}"
              f" p={p_grey[i].max():.2f}   true {truth}")

    # ---- save -----------------------------------------------------------------------
    torch.save(dict(state_dict=grey.state_dict(), config=asdict(cfg),
                    feat_mean=scaler[0], feat_std=scaler[1]),
               os.path.join(cfg.out_dir, "greybox_model.pt"))
    with open(os.path.join(cfg.out_dir, "metrics.json"), "w") as fh:
        json.dump(dict(results=results, alpha=grey.alpha.item()), fh, indent=2)
    plot_hr(phys, y, idx, grey_pred, os.path.join(cfg.out_dir, "hr_diagram.png"),
            direct="teff" in data, simulated="teff_true" in data)
    plot_spectra(data, os.path.join(cfg.out_dir, "example_spectra.png"))
    plot_history(hists, os.path.join(cfg.out_dir, "training_curves.png"))
    plot_confusion(cms, os.path.join(cfg.out_dir, "confusion_matrices.png"))
    print(f"\nSaved model, metrics and figures to {cfg.out_dir}/")


if __name__ == "__main__":
    main()
