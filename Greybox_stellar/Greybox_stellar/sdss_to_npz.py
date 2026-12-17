#!/usr/bin/env python3
"""
Build a greybox_stellar.py training file from public survey data:
spectra and spectral types from SDSS DR17, temperatures and luminosities from Gaia DR3.

Download everything and build the file (run this on your own computer):

    python sdss_to_npz.py download --per-class 200 --folder sdss_data --out sdss_stars.npz
    python greybox_stellar.py --npz sdss_stars.npz

  1. Asks SDSS for up to --per-class stellar spectra of each class O-M
     (pipeline class STAR, no redshift warnings, median S/N above --min-snr)
     and saves the list as <folder>/sdss_spectra.csv.
  2. Matches them to Gaia DR3 by position and keeps stars that have a GSP-Phot
     temperature (teff_gspphot) and a FLAME luminosity (lum_flame). If Gaia
     doesn't answer, running the command again starts here. With a Gaia account,
     add --gaia-user NAME to sign in for the archive's higher limits.
  3. Downloads their spectra into <folder>/spectra/. Files already there are skipped,
     so an interrupted download can simply be run again.
  4. Writes <folder>/catalogue.csv and the .npz file.

Already have SDSS spectra? Build the file from them without downloading:

    python sdss_to_npz.py convert --folder sdss_data --out sdss_stars.npz

  <folder>/catalogue.csv needs one row per star with columns
    file      name of its SDSS spec-PLATE-MJD-FIBER.fits file in <folder>/spectra/
    subclass  SDSS spectral subclass, e.g. G2, K5, M0V (only the letter O-M is used)
    teff      temperature, K
    lum       luminosity, L/Lsun
    z         optional: redshift from SDSS, used to shift the spectrum to rest frame

Every spectrum is shifted to rest frame and averaged onto one wavelength grid
(3,850-9,150 A, 1,024 pixels), using only pixels SDSS marks as good. Spectra with
more than 10% of the grid missing are left out, as are classes with fewer than
10 stars. The file includes a stratified 70/15/15 train/validation/test split.

Needs: numpy, pandas, astropy, scikit-learn; astroquery for "download".
"""
import argparse
import os
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

CLASSES = "OBAFGKM"
GRID = np.linspace(3850.0, 9150.0, 1024)        # rest-frame wavelength grid, Angstrom
SAS_ROOT = "https://data.sdss.org/sas/dr17"

SDSS_SQL = """
SELECT TOP {n} s.plate, s.mjd, s.fiberID, s.run2d, s.ra, s.dec, s.z, s.subClass, s.snMedian
FROM SpecObj AS s
WHERE s.class = 'STAR' AND s.zWarning = 0 AND s.snMedian > {min_snr}
  AND (s.subClass LIKE '{letter}[0-9]%' OR s.subClass = '{letter}')
"""

# Gaia in two light queries (one heavy query that also filtered on the parameters
# table ran into the archive's time limit). First the positional match, written the
# way the Gaia archive's ADQL guide recommends (explicit JOIN, uploaded table first
# in DISTANCE); then temperature and luminosity looked up by Gaia source_id.
GAIA_MATCH_ADQL = """
SELECT u.row_id, g.source_id,
       DISTANCE(POINT(u.ra, u.dec), POINT(g.ra, g.dec)) AS sep_deg
FROM tap_upload.sdss AS u
JOIN gaiadr3.gaia_source AS g
  ON DISTANCE(POINT(u.ra, u.dec), POINT(g.ra, g.dec)) < {radius_deg}
"""

GAIA_PARAMS_ADQL = """
SELECT i.source_id, ap.teff_gspphot, ap.lum_flame
FROM tap_upload.ids AS i
JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = i.source_id
"""


# -----------------------------------------------------------------------------
# Labels
# -----------------------------------------------------------------------------
def class_from_subclass(subclass):
    """'G2' -> 4, 'M0V' -> 6, 'O' -> 0; anything else (OB, Carbon, WD, CV, L5...) -> None."""
    m = re.fullmatch(r"([OBAFGKM])(\d.*)?", str(subclass).strip())
    return CLASSES.index(m.group(1)) if m else None


# -----------------------------------------------------------------------------
# Step 1-3: download (needs internet access to SDSS and Gaia)
# -----------------------------------------------------------------------------
def readable(text, limit=400):
    """Turn an HTML or text error reply into one short readable line."""
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return (text[:limit] + " ...") if len(text) > limit else (text or "(empty reply)")


def run_sdss_sql(sql, retries=2):
    """Send one SQL query to SDSS SkyServer (DR17) and return a DataFrame.
    SkyServer answers errors (for example a query that ran too long) with a message
    or a web page instead of a table; that message is raised as RuntimeError."""
    from astropy.table import Table
    from astroquery.sdss import SDSS
    problem = ""
    for attempt in range(retries + 1):
        try:
            # cache=False: a cached error reply would otherwise come back on every re-run
            text = SDSS.query_sql_async(sql, data_release=17, timeout=300, cache=False).text
        except Exception as e:                                   # network trouble
            problem = f"{type(e).__name__}: {e}"
        else:
            lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
            if lines and lines[0].strip().lower().startswith("plate,"):
                df = Table.read("\n".join(lines), format="ascii.csv").to_pandas()
                df.columns = [c.lower() for c in df.columns]
                return df
            problem = readable(text)
        if attempt < retries:
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(problem)


def query_sdss(per_class, min_snr):
    frames, failed = [], {}
    for letter in CLASSES:
        try:
            df = run_sdss_sql(SDSS_SQL.format(n=per_class, min_snr=min_snr, letter=letter))
        except RuntimeError as e:
            failed[letter] = str(e)
            print(f"  SDSS class {letter}: no answer. SDSS said: {e}")
            continue
        print(f"  SDSS class {letter}: {len(df)} spectra")
        if len(df):
            frames.append(df)
    if failed and frames:
        print(f"  Carrying on without class {', '.join(failed)}. Rare classes such as O can take SDSS\n"
              f"  too long to search; run again later to retry them (delete catalogue.csv and\n"
              f"  sdss_spectra.csv first).")
    if not frames:
        sys.exit("SDSS did not return any spectra. Its last message was:\n  "
                 + (list(failed.values())[-1] if failed else "(no rows matched)")
                 + "\nSDSS may be busy or down; try again later or with a smaller --per-class.")
    df = pd.concat(frames, ignore_index=True)
    df["run2d"] = df["run2d"].map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).str.strip()
    df["subclass"] = df["subclass"].map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).str.strip()
    return df


def gaia_query(query, columns, table, workdir, what, chunk=300):
    """Run one ADQL query against an uploaded table, returned as a DataFrame.
    Sends every row in one asynchronous job (tried twice). The Gaia archive answers
    many problems with an HTTP error (500, or 408 when a job runs too long), so if
    that job fails the rows are sent again in smaller synchronous queries of `chunk`
    rows. If those fail too, Gaia's message is raised as RuntimeError."""
    from astropy.table import Table
    from astroquery.gaia import Gaia
    upload = os.path.join(workdir, f"gaia_upload_{table}.xml")
    n = len(next(iter(columns.values())))

    def run(rows, use_async):
        Table({k: v[rows] for k, v in columns.items()}).write(upload, format="votable", overwrite=True)
        launch = Gaia.launch_job_async if use_async else Gaia.launch_job
        job = launch(query, upload_resource=upload, upload_table_name=table)
        return job.get_results().to_pandas()

    rows, res = np.arange(n), None
    for attempt in range(2):
        try:
            res = run(rows, use_async=True)
            break
        except Exception as e:                                   # Error 500/408, network trouble
            print(f"  Gaia did not answer ({what}): {readable(f'{type(e).__name__}: {e}')}")
            if attempt == 0:
                time.sleep(30)
    if res is None:
        print(f"  Trying again in smaller queries of {chunk} ...")
        parts = []
        for start in range(0, n, chunk):
            try:
                parts.append(run(rows[start:start + chunk], use_async=False))
            except Exception as e:
                raise RuntimeError(readable(f"{type(e).__name__}: {e}")) from None
        res = pd.concat(parts, ignore_index=True)
    res.columns = [c.lower() for c in res.columns]
    return res


def match_gaia(df, radius_arcsec, workdir, chunk=300):
    """Positional match to Gaia DR3. Keeps each SDSS star's nearest Gaia source within
    the radius, then keeps it only if Gaia has both a GSP-Phot temperature and a FLAME
    luminosity for that source."""
    pos = gaia_query(GAIA_MATCH_ADQL.format(radius_deg=radius_arcsec / 3600.0),
                     {"row_id": np.arange(len(df), dtype=np.int32),
                      "ra": df["ra"].to_numpy(float), "dec": df["dec"].to_numpy(float)},
                     "sdss", workdir, "position match", chunk)
    pos = pos.sort_values("sep_deg").drop_duplicates("row_id")            # nearest match
    print(f"     {len(pos)} of {len(df)} stars have a Gaia source within {radius_arcsec:g} arcsec")
    if pos.empty:
        return df.iloc[:0].assign(source_id=[], teff=[], lum=[], sep_arcsec=[])
    par = gaia_query(GAIA_PARAMS_ADQL,
                     {"source_id": pos["source_id"].to_numpy(np.int64)},
                     "ids", workdir, "temperatures and luminosities", chunk)
    par = par.dropna(subset=["teff_gspphot", "lum_flame"]).drop_duplicates("source_id")
    res = pos.merge(par, on="source_id")
    out = df.iloc[res["row_id"].to_numpy()].copy()
    out["source_id"] = res["source_id"].to_numpy()
    out["teff"] = res["teff_gspphot"].to_numpy(float)
    out["lum"] = res["lum_flame"].to_numpy(float)
    out["sep_arcsec"] = res["sep_deg"].to_numpy(float) * 3600.0
    return out.reset_index(drop=True)


def gaia_login(user):
    """Sign in to the Gaia archive (asks for the password), for its higher limits."""
    from astroquery.gaia import Gaia
    try:
        Gaia.login(user=user)
    except Exception as e:                                       # network trouble
        print(f"  Gaia sign-in failed: {readable(str(e))}")
    if getattr(Gaia, "_TapPlus__isLoggedIn", False):
        print(f"     Signed in to the Gaia archive as {user}")
    else:
        print("     Gaia sign-in did not work (check the user name and password); "
              "carrying on without signing in")


def spectrum_urls(row):
    """File name and candidate URLs, tried in order: the small 'lite' file first.
    Layout from the SDSS DR17 bulk-download guide: SDSS-I/II and SEGUE spectra
    (run2d 26, 103, 104) live under sdss/, BOSS and eBOSS spectra under eboss/.
    The last BOSS entry is the path the astroquery package uses."""
    plate, mjd, fiber = int(row["plate"]), int(row["mjd"]), int(row["fiberid"])
    run2d = str(row["run2d"])
    name = f"spec-{plate:04d}-{mjd:05d}-{fiber:04d}.fits"
    if run2d in ("26", "103", "104"):
        bases = [f"{SAS_ROOT}/sdss/spectro/redux/{run2d}/spectra/lite",
                 f"{SAS_ROOT}/sdss/spectro/redux/{run2d}/spectra"]
    else:
        bases = [f"{SAS_ROOT}/eboss/spectro/redux/{run2d}/spectra/lite",
                 f"{SAS_ROOT}/eboss/spectro/redux/{run2d}/spectra/full",
                 f"{SAS_ROOT}/sdss/spectro/redux/{run2d}/spectra/full"]
    return name, [f"{base}/{plate:04d}/{name}" for base in bases]


def download_spectra(df, spec_dir):
    os.makedirs(spec_dir, exist_ok=True)
    files, failed = [], 0
    for i, row in df.iterrows():
        name, urls = spectrum_urls(row)
        path = os.path.join(spec_dir, name)
        if not (os.path.exists(path) and os.path.getsize(path) > 0):
            for url in urls:
                try:
                    with urllib.request.urlopen(url, timeout=60) as r:
                        data = r.read()
                    with open(path + ".part", "wb") as fh:
                        fh.write(data)
                    os.replace(path + ".part", path)
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        print(f"  {name}: HTTP {e.code}")
                        break
                except (urllib.error.URLError, TimeoutError, OSError) as e:
                    print(f"  {name}: {e}")
                    break
        ok = os.path.exists(path) and os.path.getsize(path) > 0
        files.append(name if ok else "")
        failed += not ok
        if (i + 1) % 50 == 0 or i + 1 == len(df):
            print(f"  have {i + 1 - failed} of {i + 1} spectra so far (of {len(df)})")
        time.sleep(0.05)                                     # be gentle with the server
    if failed:
        print(f"  {failed} downloads failed; run the same command again to retry them")
    df = df.copy()
    df["file"] = files                                       # "" = not downloaded
    return df


# -----------------------------------------------------------------------------
# Step 4: spectra -> one grid -> .npz (works offline)
# -----------------------------------------------------------------------------
def read_sdss_spectrum(path):
    """Wavelength (A), flux, inverse variance and good-pixel mask from an SDSS spec file."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        t = h[1].data
        names = [n.lower() for n in t.columns.names]
        col = lambda n: np.asarray(t.field(names.index(n)), dtype=float)
        wl = 10.0 ** col("loglam")
        flux, ivar = col("flux"), col("ivar")
        bad = col("and_mask") != 0 if "and_mask" in names else np.zeros(len(wl), bool)
    good = (ivar > 0) & ~bad & np.isfinite(flux)
    return wl, flux, ivar, good


def rebin(wl, flux, ivar, good, grid=GRID):
    """Inverse-variance weighted mean of the good pixels in each grid bin.
    Returns the binned flux and the fraction of bins that had data."""
    edges = np.concatenate([[1.5 * grid[0] - 0.5 * grid[1]], (grid[1:] + grid[:-1]) / 2,
                            [1.5 * grid[-1] - 0.5 * grid[-2]]])
    k = np.searchsorted(edges, wl) - 1
    ok = good & (k >= 0) & (k < len(grid))
    num = np.bincount(k[ok], weights=ivar[ok] * flux[ok], minlength=len(grid))
    den = np.bincount(k[ok], weights=ivar[ok], minlength=len(grid))
    filled = den > 0
    out = np.full(len(grid), np.nan)
    out[filled] = num[filled] / den[filled]
    if filled.sum() >= 2:
        out[~filled] = np.interp(grid[~filled], grid[filled], out[filled])
    return out, filled.mean()


def build_npz(cat, spec_dir, out_path, seed=42, min_per_class=10):
    from sklearn.model_selection import train_test_split
    cat = cat[cat["file"].fillna("").astype(str) != ""].copy()     # downloaded spectra only
    cat["y"] = cat["subclass"].map(class_from_subclass)
    keep = cat["y"].notna() & cat["teff"].notna() & cat["lum"].notna() & (cat["lum"] > 0)
    print(f"{keep.sum()} of {len(cat)} stars have a usable class, temperature and luminosity")
    cat = cat[keep].reset_index(drop=True)

    fluxes, rows, skipped = [], [], 0
    for i, row in cat.iterrows():
        path = os.path.join(spec_dir, str(row["file"]))
        try:
            wl, flux, ivar, good = read_sdss_spectrum(path)
        except (OSError, KeyError, ValueError, IndexError) as e:
            print(f"  skipping {row['file']}: {e}")
            skipped += 1
            continue
        z = float(row["z"]) if "z" in cat and pd.notna(row.get("z")) else 0.0
        binned, coverage = rebin(wl / (1.0 + z), flux, ivar, good)
        if coverage < 0.9 or not np.isfinite(binned).all() or np.median(binned) <= 0:
            skipped += 1
            continue
        fluxes.append((binned / np.median(binned)).astype(np.float32))
        rows.append(i)
    print(f"{len(rows)} spectra usable, {skipped} left out (unreadable, gaps or no signal)")
    cat = cat.iloc[rows].reset_index(drop=True)
    flux = np.stack(fluxes) if fluxes else np.zeros((0, len(GRID)), np.float32)
    y = cat["y"].astype(int).to_numpy()

    counts = np.bincount(y, minlength=7)
    small = [CLASSES[k] for k in range(7) if 0 < counts[k] < min_per_class]
    if small:
        print(f"Leaving out classes with fewer than {min_per_class} stars: {', '.join(small)}")
        keep = ~np.isin(y, [CLASSES.index(c) for c in small])
        cat, flux, y = cat[keep].reset_index(drop=True), flux[keep], y[keep]
    if len(y) < 30:
        sys.exit(f"Only {len(y)} usable stars; ask for more with --per-class.")

    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
    split = np.empty(len(y), dtype="<U10")
    split[tr], split[va], split[te] = "train", "validation", "test"

    np.savez_compressed(out_path, flux=flux, wavelength=GRID,
                        teff=cat["teff"].to_numpy(float), lum=cat["lum"].to_numpy(float),
                        spectral_class=y, split=split,
                        subclass=np.array(cat["subclass"].astype(str).tolist(), dtype=str),
                        filename=np.array(cat["file"].astype(str).tolist(), dtype=str))
    counts = np.bincount(y, minlength=7)
    print(f"Wrote {len(y)} stars to {out_path}  (train {len(tr)}, validation {len(va)}, test {len(te)})")
    print("Stars per class: " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, counts)))


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="SDSS spectra + Gaia Teff/L -> greybox_stellar.py .npz")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "convert"):
        p = sub.add_parser(name)
        p.add_argument("--folder", default="sdss_data", help="where catalogue.csv and spectra/ live")
        p.add_argument("--out", default="sdss_stars.npz", help="output file for greybox_stellar.py")
        p.add_argument("--seed", type=int, default=42)
        if name == "download":
            p.add_argument("--per-class", type=int, default=200,
                           help="spectra to request from SDSS per class (default 200)")
            p.add_argument("--min-snr", type=float, default=10.0,
                           help="minimum median S/N per pixel (default 10)")
            p.add_argument("--radius", type=float, default=2.0,
                           help="Gaia match radius in arcsec (default 2)")
            p.add_argument("--gaia-user", metavar="NAME",
                           help="your Gaia archive user name: signs in (asks for the password) "
                                "for the higher limits registered users get")
    args = ap.parse_args()

    spec_dir = os.path.join(args.folder, "spectra")
    cat_path = os.path.join(args.folder, "catalogue.csv")
    sdss_path = os.path.join(args.folder, "sdss_spectra.csv")
    if args.cmd == "download":
        os.makedirs(args.folder, exist_ok=True)
        if os.path.exists(cat_path):
            cat = pd.read_csv(cat_path, dtype={"run2d": str, "subclass": str, "file": str})
            print(f"1-2/4  Resuming with the {len(cat)} stars already listed in {cat_path}\n"
                  f"       (delete it and {os.path.basename(sdss_path)} to start a new selection)")
        else:
            if os.path.exists(sdss_path):
                cat = pd.read_csv(sdss_path, dtype={"run2d": str, "subclass": str})
                print(f"1/4  Using the {len(cat)} SDSS spectra already listed in {sdss_path}\n"
                      f"     (delete that file to ask SDSS again)")
            else:
                print("1/4  Querying SDSS DR17 for stellar spectra ...")
                cat = query_sdss(args.per_class, args.min_snr)
                cat.to_csv(sdss_path, index=False)       # saved, so a Gaia failure doesn't repeat this
            print(f"2/4  Matching {len(cat)} stars to Gaia DR3 ...")
            if args.gaia_user:
                gaia_login(args.gaia_user)
            try:
                cat = match_gaia(cat, args.radius, args.folder)
            except RuntimeError as e:
                hint = ("" if args.gaia_user else
                        "\nWith a Gaia account, add --gaia-user YOUR_NAME to sign in: registered "
                        "users get longer time limits.")
                sys.exit(f"The Gaia archive did not answer. Its last message was:\n  {e}\n"
                         f"The SDSS list is saved in {sdss_path}, so running the same command "
                         f"again goes straight to the Gaia step.{hint}\nThe archive "
                         f"(https://gea.esac.esa.int/archive/) is sometimes busy or down for "
                         f"maintenance; try again later.")
            print(f"     {len(cat)} have a Gaia temperature and luminosity")
            cat["file"] = ""
            cat.to_csv(cat_path, index=False)            # saved first, so a re-run resumes
        print("3/4  Downloading spectra ...")
        cat = download_spectra(cat, spec_dir)
        cat.to_csv(cat_path, index=False)
        print(f"     catalogue saved to {cat_path}")
        print("4/4  Building the training file ...")
    else:
        cat = pd.read_csv(cat_path, dtype={"subclass": str, "file": str})
        missing = {"file", "subclass", "teff", "lum"} - set(cat.columns)
        if missing:
            sys.exit(f"{cat_path} is missing columns: {', '.join(sorted(missing))}")
    build_npz(cat, spec_dir, args.out, seed=args.seed)
    print(f"\nNext: python greybox_stellar.py --npz {args.out}")


if __name__ == "__main__":
    main()
