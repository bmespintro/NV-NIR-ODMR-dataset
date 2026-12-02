# Analysis code

These scripts compute every number in Sections S2–S7 of the Supporting
Information (SI) of *Wavelength-Resolved Near-Infrared ODMR of
Nitrogen-Vacancy Centers Extending into Telecommunication Bands* from the
data in this repository, and draw Figs. S3, S5 and S6. Figs. S1, S2 and S4
are not produced here.

The code is a collection of numbered scripts, one per step of the analysis,
with shared code in the local folder `nvodmr`. It is not an installable
package.

## Installation

Python 3.10 or newer with NumPy, SciPy, Matplotlib and lmfit:

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` gives lower bounds. `pylock.toml` (PEP 751) pins, with
hashes, the versions on Python 3.13 that produced the results in
`reference/`:

```sh
uv venv --python 3.13
uv pip sync pylock.toml
```

or, with pip 26 or newer, `pip install -r pylock.toml`.

With Nix, `nix develop` (or `direnv allow`, using `.envrc`) opens a shell with
Python, the packages from nixpkgs, ruff and uv.
The nixpkgs versions differ from `pylock.toml`; use uv inside the shell to
reproduce `reference/` exactly.

## Running

```sh
python process_all.py
```

runs all steps  and writes the result files and figures to
`results/`. Each script also runs on its own once the result files it reads
exist, for example `python 06_orientation_fit.py --model free-E`. All scripts
take two optional arguments: the root folder of the dataset (default: the
parent of this folder) and `--results DIR`.

## Steps

| Script | Reads | Computes | SI |
|---|---|---|---|
| `01_contrast.py` | `600 nm filter (InGaAs)/Photoluminescence` | ODMR contrast dI/I, from the lock-in ratio and from microwaves on/off, in three bands and for the ZPL without background | S2 |
| `02_signal_strength.py` | `1000 nm filter (InGaAs)/Wavelength sweep`, `.../Averaged telecom band ODMR` | signal, sweep-to-sweep SD, SNR, noise floor, drift of the ZPL, repeatability | S3, Table S1 |
| `03_spectral_structure.py` | `1000 nm filter (InGaAs)/Wavelength sweep` | sign of the NIR signal, second-order ZPL, vibronic maxima, multi-phonon fraction | S5 |
| `04_zero_field_lineshape.py` | `1000 nm filter (InGaAs)/Wavelength-frequency map` | two complex Lorentzians (Eq. S1) per detection band: doublet center and separation, widths, correlation with the 1042 nm band | S4, Table S2 |
| `05_lorentzian_peak_table.py` | `532 nm filter (PMT)/B sweep 3/680nm_map.csv` | eight complex Lorentzians for each of the 211 spectra between -33 and -6 mT | S6, first step |
| `06_orientation_fit.py` | results of 04 and 05 | field direction, D and the field magnitudes from the spin Hamiltonian (Eqs. S2, S3); with `--model free-E` and `--field-range` the checks of Table S3 | S6, Table S3 |
| `07_matched_field_comparison.py` | both map exports, result of 06 | effective fields; resonance frequencies and widths of the two channels at matched field | S7 |
| `08_figures.py` | results of 04 and 07 | Figs. S3 and S6 | Figs. S3, S6 |
| `09_field_maps.py` | both map exports, result of 06 | effective fields of all spectra between 6 and 33 mT and the lines B_eff = s B_Hall + b0; Fig. S5 | S6, Fig. S5 |

`process_all.py` runs them in this order and runs `06_orientation_fit.py`
four times: the result, E free, and the spectra above and below 20 mT.

## Output

All frequencies are in MHz, fields in mT and angles in degrees unless a key
says otherwise. Uncertainties are standard errors (keys ending in `_err_*`).

| File | Keys |
|---|---|
| `contrast.json` | `bands.<band>.lockin`, `.on_off`: dI/I; `zpl_background_subtracted.lockin`, `.on_off` |
| `signal_strength.json` | `table[]`: `wavelength_nm`, `energy_below_zpl_mev`, `signal_mv`, `relative_to_zpl`, `sweep_to_sweep_relative_sd`, `snr_single_sweep`, `snr_mean` (Table S1); `noise_floor_uv` (uV per point and sweep); `zpl_drift` (first and last sweep, mV, and relative change); `microwave_frequency_ghz.earlier`, `.later`; `repeatability.<1310 or 1550>.earlier_mv`, `.later_mv`, `.later_over_earlier`; `ratio_1550_1310.earlier`, `.later` |
| `spectral_structure.json` | `is_positive` (between `positive_between_nm`), `last_negative_below_zpl_nm`, `second_order_zpl_ratio`, `maxima[]` (`wavelength_nm`, `energy_below_zpl_mev`), `multiphonon_fraction.<1215 or 1260>` (`energy_below_zpl_mev`, `fraction`), `poisson_weight_n_ge_2`, `huang_rhys_s` |
| `zero_field_lineshape.json` | `bands.<band>`: `center_nm` and `half_width_nm` of the band; `sign` (-1: inverted); `fit` (`f0_mhz`, `width_mhz` = FWHM, `amplitude`, `phase_rad`, `phase_free`, `offset`, `noise` in V, `redchi`, and errors); `center_mhz`, `separation_mhz`, `center_rel_1042_mhz` (Table S2); `correlation_with_1042`; `plot` (normalized data and fit for Fig. S3) |
| `peak_table_680nm.json` | `spectra[]`: `row` of the map, `field_hall_mt`, and the fit parameters as above for eight lines |
| `orientation_fit*.json` | `theta_deg`, `phi_deg` (quoted direction, see below) and `theta_phi_err_deg`; `angles_to_nv_axes_deg`, `angles_err_deg`; `field_direction` (fitted unit vector, cubic frame); `D_mhz`, `E_mhz`, `E_fitted` and errors; `rms_residual_mhz`, `reduced_chi2`, `median_frequency_error_mhz`, `n_spectra`, `n_frequencies`; `field_vs_hall.slope`, `.intercept_mt` (\|B\| = slope \|B_Hall\| + intercept) |
| `matched_field_comparison.json` | `comparisons[]`: `nominal_field_mt`, and per channel (`680nm`, `1310nm`) `rows`, `hall_mt`, `b_eff_mt`, `f0_mhz`, `width_mhz`; `difference_mhz` (1310 nm minus 680 nm). `summary`: statistics of the differences and widths quoted in S7 |
| `hall_calibration.json` | per map: `slope` s, `offset_mt` b0, `n_spectra`, deviations from the line (`rms_deviation_mt`, `max_abs_deviation_mt`), `max_rms_residual_of_field_fits_mhz`, and `spectra` (Hall and effective field of every spectrum) |

The figures are `fig_si_zero_field_lineshape.pdf` (Fig. S3),
`fig_si_field_maps.pdf` (Fig. S5) and `fig_si_matched_field.pdf` (Fig. S6).

`reference/` holds the JSON files of the run behind the SI.

## Conventions

- **Lock-in sign.** The in-phase output X is used with the sign of the data
  files: the ZPL signal is positive, and the microwave-induced change of the
  visible fluorescence is negative.
- **Uncertainties** are printed in parenthesis notation, `0.75(14) MHz`
  meaning 0.75 MHz with a standard error of 0.14 MHz. Fit uncertainties come
  from the covariance matrix scaled by the reduced chi-square.
- **Field direction.** Polar angle theta from [001] and azimuth phi from
  [100] towards [010] in the cubic crystal frame (SI Fig. S4), in which the
  NV axes point along [111], [-1-11], [-11-1] and [1-1-1]. Directions related
  by a symmetry operation of the cubic crystal have the same angles to the
  NV axes; with E = 3.2 MHz their spectra differ very little. The direction
  is quoted for the equivalent one with 0 <= Bx <= By <= Bz, that is
  theta <= 54.7 deg and 45 deg <= phi <= 90 deg. The angles between the field
  and the NV axes do not depend on this choice.
- **Spin Hamiltonian.** E is fixed at half the separation of the zero-field
  doublet at 1042 nm (Table S2); D is fitted, because the frequency axis of
  the swept field maps is offset by about 2 MHz from that of the
  wavelength-frequency map (see the data notes). Reversing the field leaves
  the spectrum unchanged, so only |B| enters.
- **Effective field.** The field at the sample, |B_eff|, is determined for
  each spectrum from its own resonance frequencies (SI Section S7, steps
  (i)-(iii)), because the two maps were recorded in separate runs and the
  Hall reading is not exactly the field at the sample.

## Notes on the data

- **Header line 4** holds the instrument set-up in 30-character slots
  (microwaves; spectrometer; magnet), but temperature readers can overwrite
  it. The scripts parse the microwave frequency from `setcw` or
  `sethpsweeper` and stop with an error if neither is there.
- The comment line of the files in `1000 nm filter (InGaAs)` reads "800 nm
  LPF". The data show the edge of the 1000 nm filter (no signal below about
  990 nm).
- **Wavelength sweeps** (`ihr_sweep`): the lock-in outputs X, Y and R are
  read one after another right after each monochromator step, without a
  settling time. With a time constant of 0.1 s and about 0.16 s per point,
  each reading still contains part of the signal at the previous wavelength,
  so sharp features such as the ZPL are slightly shifted and broadened in
  the scan direction, and R agrees with the magnitude of X and Y only on
  average. The scan overshoots its end by up to 1 nm; the extra points are
  not saved.
- **Frequency sweeps** (`cavityli`, field maps): the frequency axis is
  computed from the start, stop and number of points of a continuous sweep,
  not measured. The zero-field resonances of both field maps lie about
  2 MHz higher than in the wavelength-frequency map, which was recorded at
  fixed frequencies; the orientation fit absorbs this offset in D.

## Tests

```sh
python -m pytest
```

The tests check the spin Hamiltonian, the rotation and the symmetry
conventions against independent calculations, the lineshape and fits on
synthetic data, the readers on the files of this repository, and the
orientation fit on synthetic frequencies. The slow test runs the complete
analysis and compares every number with `reference/` to a relative 1e-6,
which holds in the environment of `pylock.toml`.

## How to cite

Cite the paper and this repository; `CITATION.cff` at the root of the
repository has the details.

## License

The code in this folder is released under the MIT license (`LICENSE`). The
data in this repository are released under CC BY 4.0 (`../LICENSE`).
