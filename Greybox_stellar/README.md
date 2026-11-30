# Grey-box stellar classification: HR diagram + 1-D CNN

This project classifies stars into the Harvard spectral classes O, B, A, F, G, K and M. It combines two models:
- **White box:** Hertzsprung–Russell (HR) diagram physics that you can read line by line.
- **Black box:** a 1-D convolutional neural network (CNN) that reads each star's spectrum.

The physics makes a first guess from the star's temperature, and the CNN learns how far to correct it. Fixed HR-diagram rules then add a luminosity class (I, III, V or white dwarf), giving labels such as `K III`.

Everything lives in one script, `greybox_stellar.py`. It runs on a CPU; no GPU is needed.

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
| `split` | (N,) | Optional: `train`, `validation` or `test`. Without it, the script makes a stratified 70/15/15 split. |
| `star_type` | (N,) | Optional: 0–5, used only to score the luminosity rules (see below) |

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
