#!/usr/bin/env python3
"""
Convert your own star catalogue + spectra into the .npz format that
greybox_stellar.py reads with --npz. Run it once, then train:

  python convert_to_npz.py --catalog my_stars.csv --spectra my_spectra.npy \
                           --wavelengths my_wavelengths.npy --out my_stars.npz
  python greybox_stellar.py --npz my_stars.npz

Inputs
  --catalog      CSV, one row per star, with a spectral type (e.g. "G2V"),
                 temperature in K and luminosity in L/Lsun (column names below)
  --spectra      .npy array (N, n_pix): one spectrum per row, same order as the CSV,
                 all on the same wavelength grid
  --wavelengths  .npy array (n_pix,): that grid, in Angstrom (optional, used for plots)

Stars whose type does not start with O, B, A, F, G, K or M, or that have a missing
temperature or luminosity, are left out.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Make a greybox_stellar.py .npz from a CSV + spectra")
    ap.add_argument("--catalog", required=True, help="CSV, one row per star")
    ap.add_argument("--spectra", required=True, help=".npy array (N, n_pix), same row order")
    ap.add_argument("--wavelengths", help=".npy array (n_pix,) in Angstrom (optional)")
    ap.add_argument("--out", default="my_stars.npz", help="output file (default my_stars.npz)")
    ap.add_argument("--class-col", default="sptype", help="spectral-type column (default sptype)")
    ap.add_argument("--teff-col", default="teff", help="temperature column, K (default teff)")
    ap.add_argument("--lum-col", default="lum", help="luminosity column, L/Lsun (default lum)")
    ap.add_argument("--log-lum", action="store_true",
                    help="the luminosity column holds log10(L/Lsun) instead of L/Lsun")
    args = ap.parse_args()

    cat = pd.read_csv(args.catalog)
    flux = np.load(args.spectra)
    if len(flux) != len(cat):
        raise SystemExit(f"{args.catalog} has {len(cat)} rows but {args.spectra} "
                         f"has {len(flux)} spectra; they must match row for row")

    lum = cat[args.lum_col].to_numpy(dtype=float)
    if args.log_lum:
        lum = 10.0 ** lum

    classes = {c: i for i, c in enumerate("OBAFGKM")}
    y = cat[args.class_col].astype(str).str.strip().str[0].str.upper().map(classes)
    keep = (y.notna() & cat[args.teff_col].notna()).to_numpy() & np.isfinite(lum)

    arrays = dict(
        flux=flux[keep].astype(np.float32),
        teff=cat[args.teff_col].to_numpy(dtype=float)[keep],     # K
        lum=lum[keep],                                           # L/Lsun
        spectral_class=y[keep].astype(int).to_numpy(),           # 0-6 = O..M
    )
    if args.wavelengths:
        arrays["wavelength"] = np.load(args.wavelengths)
    np.savez_compressed(args.out, **arrays)

    counts = np.bincount(arrays["spectral_class"], minlength=7)
    print(f"Kept {keep.sum()} of {len(keep)} stars -> {args.out}")
    print("Stars per class: " + ", ".join(f"{c} {n}" for c, n in zip("OBAFGKM", counts)))


if __name__ == "__main__":
    main()
