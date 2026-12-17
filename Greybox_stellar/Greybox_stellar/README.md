# Grey-box stellar classification: HR diagram + 1-D CNN

This project classifies stars into the Harvard spectral classes O, B, A, F, G, K and M. It combines two models:
- **White box:** Hertzsprung–Russell (HR) diagram physics that you can read line by line.
- **Black box:** a 1-D convolutional neural network (CNN) that reads each star's spectrum.

The physics makes a first guess from the star's temperature, and the CNN learns how far to correct it. Fixed HR-diagram rules then add a luminosity class (I, III, V or white dwarf), giving labels such as `K III`.

The classifier lives in one script, `greybox_stellar.py`, and runs on a CPU; no GPU is needed. Two helper scripts turn other data into its input format: `sdss_to_npz.py` for real survey stars and `convert_to_npz.py` for your own files.

## Quick start

```bash
pip install -r requirements.txt
python greybox_stellar.py --npz synthetic_stars.npz --out results
```

This trains the combined model and, for comparison, a CNN-only model on the 9,000 stars in `synthetic_stars.npz`. It writes the figures and metrics in [`results/`](results/), plus the trained model (`greybox_model.pt`, not committed). Training both models takes a few minutes on a CPU.

Other ways to run it:

```bash
python greybox_stellar.py                                          # stars simulated by the script itself
python greybox_stellar.py --catalog stars.csv --spectra flux.npy   # your own photometry + spectra
```

To train on real stars, see [Using real survey data](#using-real-survey-data).

| Option | What it does |
|---|---|
| `--npz FILE` | Train on an `.npz` file (format below) |
| `--catalog CSV --spectra NPY` | Train on a CSV of colours and magnitudes plus an array of spectra (format below) |
| `--out DIR` | Where to write results (default `outputs/`) |
| `--epochs N` | Maximum training epochs (default 40; training stops early when validation loss stops improving) |
| `--lambda-phys X` | Weight of the physics-consistency term in the loss (default 0.1) |
| `--no-baseline` | Skip training the CNN-only comparison model |
| `--seed N` | Random seed (default 42) |
| `--n-stars N` | Number of stars to simulate when no data file is given (default 8,000) |
| `--ebv-prior X` | Typical dust reddening E(B−V) assumed when a CSV has no `ebv` column (default 0.08) |

## What's in this repository

| File | What it is |
|---|---|
| `greybox_stellar.py` | The whole pipeline: physics, data loading, CNN, training, testing and figures |
| `synthetic_stars.npz` | 9,000 synthetic stars: spectra, temperatures, luminosities, labels and a fixed train/validation/test split (33 MB) |
| `synthetic_stars_catalogue.csv` | The same stars without spectra, one row per star, for browsing. It is not an input format for the script. |
| `results/` | Figures and metrics from the quick-start run |
| `sdss_to_npz.py` | Downloads real stars (SDSS spectra, Gaia temperatures and luminosities) and builds an `.npz` file |
| `convert_to_npz.py` | Turns your own CSV of stars plus an array of spectra into an `.npz` file |
| `requirements.txt` | Python packages needed |
| `LICENSE` | MIT license |

## How it works

1. **Physics guess.** From the star's temperature, the physics works out the probability that it falls in each class's temperature range, allowing for measurement error. The ranges are O above 30,000 K; B 10,000–30,000 K; A 7,500–10,000 K; F 6,000–7,500 K; G 5,200–6,000 K; K 3,700–5,200 K; M below 3,700 K.
2. **Reading the spectrum.** Four convolution layers slide filters along the spectrum, learn to respond to absorption lines and molecular bands, and condense it into 128 numbers.
3. **Merging.** Those 128 numbers are joined with 32 numbers derived from four physics features: temperature, luminosity, height above the main sequence and temperature uncertainty. A small network turns them into seven class scores. The log of the physics guess is then added, multiplied by a weight α that the model learns.
   - α near 0 means the model ignores the physics; α near 1 means it trusts it fully.
   - Training also adds a small penalty (`--lambda-phys`) when predictions stray far from the physics guess. Rare classes get more weight, so the model doesn't just learn the most common class.
4. **Training and testing.** The model trains on the training stars and stops when the validation loss stops improving. It is scored once, at the end, on test stars it has never seen. Feature scaling uses the training stars only.
5. **Luminosity class.** This is never learned. Fixed rules use the star's height above a main-sequence line:
   - more than 2 dex below the line → white dwarf (WD)
   - more than 0.8 dex above the line → supergiant (I) if log L ≥ 3.5, otherwise giant (III)
   - otherwise → main sequence (V)

When starting from photometry (`--catalog`) rather than temperature and luminosity, the physics also converts B−V colour to temperature (Ballesteros 2012), applies a bolometric correction (Flower 1996, with the coefficients corrected by Torres 2010) and allows for interstellar dust.

## Data formats

**`.npz` file** (`--npz`):

| Array | Shape | Contents |
|---|---|---|
| `flux` | (N, n_pix) | Spectra on one common wavelength grid |
| `teff` | (N,) | Effective temperature, K |
| `lum` | (N,) | Luminosity, L/L☉ |
| `spectral_class` | (N,) | 0–6 for O, B, A, F, G, K, M |
| `wavelength` | (n_pix,) | Optional: wavelength in Å, used for plots |
| `split` | (N,) | Optional: `train`, `validation` or `test`. Without it, the script makes a 70/15/15 split that keeps class proportions, or a plain random one if a class has fewer than 7 stars. |
| `star_type` | (N,) | Optional: 0–5, used only to score the luminosity rules (see below) |

Any other arrays in the file are ignored.

`synthetic_stars.npz` follows this format. Its spectra cover 3,800–9,200 Å in 1,024 pixels. Temperatures run from 1,066 to 76,921 K and luminosities from 5×10⁻⁶ to 1.3×10⁷ L☉. There are 1,500 stars of each star type; the split is 6,300 / 1,350 / 1,350.

The star types are scored against the luminosity rules like this:

| `star_type` | Name | Counted as correct |
|---|---|---|
| 0 | Brown dwarf | V |
| 1 | Red dwarf | V |
| 2 | White dwarf | WD |
| 3 | Main sequence | V |
| 4 | Giant/Supergiant | III or I |
| 5 | Hypergiant | I |

**CSV + spectra** (`--catalog` and `--spectra`): a CSV with one row per star and columns `spectral_class` (for example `G2V`; only the first letter is used), `bv` (B−V colour) and either `abs_mag` (absolute V magnitude) or `app_mag` and `parallax_mas`. An optional `ebv` column gives dust reddening from a dust map. The `.npy` file holds the spectra, one row per star, in the same order.

## Using real survey data

`sdss_to_npz.py` builds a training file from public surveys. Spectra and spectral types come from SDSS DR17, and temperatures and luminosities come from Gaia DR3. It needs an internet connection; the extra packages it uses (`astropy`, `astroquery`) are in `requirements.txt`.

It works with these two releases only. SDSS releases from DR18 onwards name and store spectrum files differently. Older Gaia releases also won't work: DR1 has no temperatures or luminosities, and DR2 uses different column names.

```bash
python sdss_to_npz.py download --per-class 200 --folder sdss_data --out sdss_stars.npz
python greybox_stellar.py --npz sdss_stars.npz --out sdss_results
```

Try `--per-class 50` first to check everything works before a larger download.

The `download` step:
1. Asks SDSS for up to 200 stellar spectra of each class (`--per-class`), with no redshift warnings and a median signal-to-noise above 10 (`--min-snr`). The list is saved straight away as `sdss_data/sdss_spectra.csv`.
2. Matches them to Gaia DR3 within 2″ (`--radius`): first by position, then it looks up the matched sources and keeps the stars that have both a GSP-Phot temperature and a FLAME luminosity. If the Gaia Archive doesn't answer (it reports problems as "Error 500", or "Error 408" when a query runs too long), the script retries, then tries smaller queries. If those fail too, it shows Gaia's message; run the same command later and it starts again from this step, without asking SDSS again. The archive gives registered users longer time limits: with a free [Gaia archive account](https://gea.esac.esa.int/archive/), add `--gaia-user YOUR_NAME` and the script signs in (it asks for your password).
3. Downloads their spectra into `sdss_data/spectra/` and writes `sdss_data/catalogue.csv`. If the download is interrupted, run the same command again: it reuses the saved star list and fetches only the missing files. Delete `catalogue.csv` and `sdss_spectra.csv` to start a new selection.
4. Shifts each spectrum to its rest frame and averages it onto one grid (3,850–9,150 Å, 1,024 pixels), using only pixels SDSS marks as good. It then writes the `.npz` file with a stratified 70/15/15 split.

Spectra with more than 10% of the grid missing are left out, and so are classes with fewer than 10 stars. SDSS has very few O stars, so expect that class to drop out. Searching for rare classes can also take longer than SDSS allows; if SDSS can't answer for a class, the script shows SDSS's message and carries on with the others.

### Data sources

`download` fetches everything itself, so you only need these pages to look at the data or to collect it by hand.

| What | Link | Notes |
|---|---|---|
| SDSS DR17 overview | [sdss4.org/dr17](https://www.sdss4.org/dr17/) | Start page for the release, with links to the tools below |
| SDSS DR17 spectrum files | [data.sdss.org/sas/dr17](https://data.sdss.org/sas/dr17) | Where `sdss_to_npz.py` downloads from |
| SDSS spectrum viewer | [dr17.sdss.org](https://dr17.sdss.org/) | Browse and download individual spectra |
| SDSS CasJobs | [skyserver.sdss.org/casjobs](https://skyserver.sdss.org/casjobs/) | SQL queries for building a star list; choose DR17 as the context |
| SDSS SkyServer | [skyserver.sdss.org/public](https://skyserver.sdss.org/public/) | Browser tools for the same catalogue |
| SDSS file formats | [data.sdss.org/datamodel](https://data.sdss.org/datamodel/) | What's inside each `spec-*.fits` file |
| Gaia Archive | [gea.esac.esa.int/archive](https://gea.esac.esa.int/archive/) | Where `sdss_to_npz.py` gets `teff_gspphot` and `lum_flame` |
| Gaia DR3 overview | [cosmos.esa.int/web/gaia/dr3](https://www.cosmos.esa.int/web/gaia/dr3) | Release information and documentation |
| Gaia bulk downloads | [cdn.gea.esac.esa.int/Gaia/gdr3](https://cdn.gea.esac.esa.int/Gaia/gdr3/) | Whole-table files, very large. Use the astrophysical parameters folder, not `gaia_source`. |

### Collecting the data by hand

To build the training file from data you download yourself:
1. **Star list.** In CasJobs, with DR17 as the context, run this once per class letter (change `G` to `O`, `B`, `A`, `F`, `K` or `M`):

    ```sql
    SELECT TOP 200 s.plate, s.mjd, s.fiberID, s.run2d, s.ra, s.dec, s.z, s.subClass, s.snMedian
    FROM SpecObj AS s
    WHERE s.class = 'STAR' AND s.zWarning = 0 AND s.snMedian > 10
      AND s.subClass LIKE 'G[0-9]%'
    ```

2. **Spectra.** Files are named `spec-PLATE-MJD-FIBER.fits`, for example `spec-0266-51602-0001.fits`, and go in `sdss_data/spectra/`. For a few stars, download them from the spectrum viewer. For many, save the CasJobs result as `casjobs_result.csv`, turn it into a list of links, and download them with `wget`, following SDSS's [bulk-download guide](https://www.sdss4.org/dr17/data_access/bulk/):

    ```python
    import pandas as pd

    cat = pd.read_csv("casjobs_result.csv", dtype={"run2d": str})
    cat.columns = [c.lower() for c in cat.columns]
    with open("urls.txt", "w") as f:
        for r in cat.itertuples():
            name = f"spec-{r.plate:04d}-{r.mjd:05d}-{r.fiberid:04d}.fits"
            if r.run2d in ("26", "103", "104"):       # SDSS-I/II and SEGUE
                base = f"https://data.sdss.org/sas/dr17/sdss/spectro/redux/{r.run2d}/spectra"
            else:                                      # BOSS and eBOSS
                base = f"https://data.sdss.org/sas/dr17/eboss/spectro/redux/{r.run2d}/spectra/lite"
            f.write(f"{base}/{r.plate:04d}/{name}\n")
    ```

    ```bash
    wget -nv -nd -P sdss_data/spectra -i urls.txt
    ```
3. **Temperature and luminosity.** Look up each star by position in the Gaia Archive and take `teff_gspphot` and `lum_flame` from the `gaiadr3.astrophysical_parameters` table. `GAIA_ADQL` in `sdss_to_npz.py` is the exact matching query.
4. **Catalogue.** Write `sdss_data/catalogue.csv`, one row per star, with columns `file` (the spectrum's file name), `subclass` (for example `G2`), `teff` (K), `lum` (L/L☉) and optionally `z` (redshift).
5. **Build the file:**

    ```bash
    python sdss_to_npz.py convert --folder sdss_data --out sdss_stars.npz
    ```

### Things to know

Labels and physics inputs are noisier here than in the synthetic file:
- SDSS subclasses come from SDSS's automatic template fits, not from classification by eye.
- Gaia GSP-Phot temperatures have known systematic offsets.

If you publish results based on SDSS or Gaia data, include the acknowledgements they ask for: see [How to cite SDSS](https://www.sdss.org/collaboration/citing-sdss/) (DR17 is part of SDSS-IV) and the [Gaia credits page](https://www.cosmos.esa.int/web/gaia-users/credits).

### Other data

`convert_to_npz.py` turns a CSV of stars plus an `.npy` array of spectra into an `.npz` file. The CSV needs a spectral type, a temperature in K and a luminosity in L/L☉ for each star, and the spectra must all share one wavelength grid. Run `python convert_to_npz.py --help` for its options, including different column names and log luminosity.

## Results on `synthetic_stars.npz`

Scores on the 1,350 test stars from the quick-start run:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Physics only (white box) | 89.6% | 0.826 |
| CNN only (black box) | 95.5% | 0.928 |
| Combined (grey box) | 94.6% | 0.922 |

The HR-diagram rules gave the right luminosity class for 92.4% of the test stars. The combined model learned a physics weight of α = 0.60.

On this dataset the physics does not improve on the CNN alone. A gap this small can come from training randomness, so compare several seeds before drawing conclusions. The likely reason is that the physics uses fixed textbook temperature ranges, while this dataset's classes overlap more. For example, its G stars span roughly 4,700–6,300 K, against 5,200–6,000 K in the script, and physics alone gets only 54% of them right. Fitting the class ranges and the main-sequence line to the training stars is the natural next step.

![HR diagram of the stars, coloured by spectral class, and the combined model's test-set errors](results/hr_diagram.png)

![Confusion matrices for physics only, CNN only and the combined model](results/confusion_matrices.png)

`results/` also holds `training_curves.png`, `example_spectra.png` and `metrics.json`. Numbers can differ slightly on other machines and library versions.

## References

- Ballesteros, F. J. (2012). New insights into black bodies. *EPL*, 97, 34008.
- Flower, P. J. (1996). Transformations from theoretical Hertzsprung–Russell diagrams to color-magnitude diagrams. *ApJ*, 469, 355.
- Torres, G. (2010). On the use of empirical bolometric corrections for stars. *AJ*, 140, 1158.

## License

MIT; see [`LICENSE`](LICENSE).
