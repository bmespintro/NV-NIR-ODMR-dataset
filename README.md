# NV-NIR-ODMR dataset

Raw data and analysis code for

> B. Göblyös, S. Kollarics, R. Kucsera, D. Plitt, K. Koltai, L. Forró,
> B. G. Márkus and F. Simon, *Wavelength-Resolved Near-Infrared ODMR of
> Nitrogen-Vacancy Centers Extending into Telecommunication Bands*,
> submitted to Advanced Quantum Technologies.

The measurements are wavelength-resolved and field-dependent optically
detected magnetic resonance (ODMR) of an NV ensemble in diamond, recorded at
room temperature with 532 nm excitation, a grating spectrometer, and lock-in
detection of the microwave-modulated emission. Table S4 of the Supporting
Information (SI) lists where each data set is used.

`analysis/` holds the Python scripts that compute every number of SI
Sections S2–S7 from these files and draw Figs. S3, S5 and S6; see
[`analysis/README.md`](analysis/README.md).

## Folders

The comment lines of the files call the sample "D4".

| Folder | Content | Conditions | Used in |
|---|---|---|---|
| `600 nm filter (InGaAs)/Wavelength-frequency map` | 100 wavelength sweeps, 900–2000 nm, one per microwave frequency from 2.800 to 2.950 GHz (1–3 MHz steps); 19 March 2026 | InGaAs detector, 3 mW, 0.5 mm slits, zero field | SI Fig. S2 |
| `600 nm filter (InGaAs)/Photoluminescence` | `mw_off.dat` and `mw_on.dat`: PL spectra with the excitation chopped, microwaves off and on; `odmr.dat`: ODMR spectrum with amplitude-modulated microwaves; 20 March 2026 | InGaAs, 3 mW, 2.875 GHz, zero field | SI Section S2 (contrast) |
| `1000 nm filter (InGaAs)/Wavelength sweep` | 20 consecutive ODMR spectra, 950–2100 nm; 15 April 2026 | InGaAs, 90 mW, 2.874 GHz, 2 mm slits, zero field | SI Table S1, Section S5 |
| `1000 nm filter (InGaAs)/Averaged telecom band ODMR` | 80 ODMR spectra, 1200–1750 nm; 13 April 2026 | as above, but 2.870 GHz | SI Section S3 (repeatability) |
| `1000 nm filter (InGaAs)/Wavelength-frequency map` | 75 ODMR spectra, 950–2100 nm, at 2790–2938 MHz in 2 MHz steps, recorded in shuffled order; 14 April 2026 | InGaAs, 90 mW, 2 mm slits, zero field | main text Fig. 2b; SI Table S2, Fig. S3 |
| `1000 nm filter (InGaAs)/B sweep 1310 nm` | `1310nm_map.csv`: field map at 1310 nm, 128 frequency sweeps (2–4 GHz) from -34.7 to +32.2 mT in 0.53 mT steps. Also 128 `.dat` files of the run `magnet_map_7_1310nm` (23 April 2026); see the note below | InGaAs, 2 mm slits | main text Fig. 3; SI Figs. S5, S6 |
| `532 nm filter (PMT)/B sweep 1` | 128 frequency sweeps, run `magnet_map_1_680nm`, 27 April 2026 | photomultiplier tube at 680 nm, 2 mm slits | not used |
| `532 nm filter (PMT)/B sweep 2` | 512 frequency sweeps, run `magnet_map_2_680nm`, 27–28 April 2026, recorded by the partial jobs | as above | not used |
| `532 nm filter (PMT)/B sweep 3` | `680nm_map.csv`: field map at 680 nm, 512 frequency sweeps from -34.4 to +32.5 mT in 0.13 mT steps | as above | SI Figs. S5, S6, Table S3 |

The `.dat` files of a series are numbered in acquisition order. `scan.job`
(and `partial*.job`) are the job files that recorded them.

## File formats

**`.dat` files** are written by the acquisition program. They start with
five quoted header lines:

1. file name and time stamp;
2. free-text comment (sample, laser power, microwave power and amplifier);
3. scan command;
4. instrument set-up in 30-character slots for the microwaves, the
   spectrometer and the magnet;
5. lock-in set-up, `setlockin <reference (Hz)> <amplitude (V)> <phase (deg)>
   <time constant (s)> <sensitivity (V)>`.

A line `<number of columns>,<number of rows>` and comma-separated data rows
follow, with Windows line endings. There are two kinds of scans:

- **Wavelength sweeps**, `ihr_sweep <start (nm)> <end (nm)> <step (nm)> ...`:
  columns wavelength (nm), auxiliary input 3 (V), and the lock-in outputs
  X, Y and R (V).
- **Frequency sweeps**, `cavityli <power (dBm)> <start (GHz)> <stop (GHz)>
  <points> <sweeps> <fit> <init>`: columns frequency (GHz), X, Y and
  auxiliary input 3 (V).

Header line 4 holds the microwave set-up as `setcw <power (dBm)> <frequency
(GHz)> ...` or `sethpsweeper <power (dBm)> 0 <frequency (GHz)> ...` (mode 0 is
continuous wave), the spectrometer set-up as `ihr_setup <four slit widths
(mm)> <grating> <wavelength (nm)>`, and the magnet set-up as
`seth_xesr_precise ... <current (A)>`.

**`*_map.csv` files** are exports of the field maps: comment lines start
with `#`, and the columns are microwave frequency (GHz), field from the
calibrated Hall probe (mT) and ODMR signal (V), in blocks of constant field.

## License

The data are released under the Creative Commons Attribution 4.0
International license ([`LICENSE`](LICENSE)). The analysis code in
`analysis/` is released under the MIT license
([`analysis/LICENSE`](analysis/LICENSE)).
