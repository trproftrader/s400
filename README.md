# Credible Threats and the Price of Consent: Türkiye's S-400/F-35 Dilemma — code and data

This repository holds the Python code, the input files from which every number in the paper was produced, and the output files that contain all of its results. Checking a result does not require running code: comparing the relevant row of an output file with the figure or table in the paper is enough. The steps of the calculation are in Section 5 of the paper. To reproduce the results, see [Running the code](#running-the-code).

Random draws (5,000 Monte Carlo draws) use fixed seeds; the calculations gave identical results on two different computers.

## Repository layout

```
input/                  data read by the model
output/                 results produced by the model
sources/                one module per data source (downloading and reading)
config.py, common.py    settings and shared helpers
collect_model_data.py   step 1: indicators -> model_params.csv
build_vector.py         step 1 (called by collect_model_data.py): dyadic indicators
build_dyad_db.py        step 1 (called by collect_model_data.py): dyadic panel database
calibrate_params.py     step 2: parameter indices, calibration, Monte Carlo
validate_model.py       step 3: decomposition of the margin, required P, validation
outside_option.py       step 4a: outside option (F-16 substitute)
scenarios_2027.py       step 4b: 2027 scenarios
robustness.py           step 5: other parameter ranges, comparable scenario steps
requirements.txt        Python packages
```

## Running the code

Python 3.10 or later. Install the packages:

```
pip install -r requirements.txt
```

The scripts read from and write to a `data/` folder (created on first run, not stored in the repository). Run every command from the repository root.

### Route A: reproduce the results from `model_params.csv` (recommended)

This route needs no internet connection and no API keys. It starts from the 20 indicators in `input/model_params.csv` and reproduces every file in `output/`.

```
mkdir -p data/raw/chronology data/processed/model
cp input/key_events.csv data/raw/chronology/
cp input/model_params.csv data/processed/model/

python calibrate_params.py    # proxy_scores, param_index, calibration
python validate_model.py      # decomposition, required_shift, validation
python outside_option.py      # outside_option, outside_option_required
python scenarios_2027.py      # scenarios_2027
python robustness.py          # range_sensitivity, range_required_p, axis_sensitivity
```

The results are written to `data/processed/model/`, each step with a short text report (`*_report.txt`). Each CSV file there should match the file of the same name in `output/`.

### Route B: rebuild the indicators from the original sources

This route rebuilds `model_params.csv` itself and then runs Route A. It needs an internet connection, and some sources have to be downloaded by hand.

1. Put the hand-coded and hand-collected files where the scripts look for them:

   ```
   mkdir -p data/raw/manual data/raw/chronology data/raw/congress
   cp input/energy_imports_manual.csv input/gas_imports_manual.csv input/tourism_arrivals_manual.csv data/raw/manual/
   cp input/key_events.csv data/raw/chronology/
   cp input/class_overrides.csv data/raw/congress/
   ```

2. Download the sources that have no open API and place them in the folder named in the first lines of each module:
   - SIPRI arms transfers (CSV export from armstransfers.sipri.org) → `data/raw/sipri/` (`sources/sipri.py`)
   - ATOP 5.1 dyad-year file (atopdata.org) → `data/raw/atop/` (`sources/atop.py`)

   World Bank WDI, IMF trade and the UN voting data (Harvard Dataverse) are downloaded automatically.

3. API keys (free), given as environment variables:
   - `CONGRESS_API_KEY` (required for the bills): https://api.congress.gov/sign-up/
   - `COMTRADE_KEY` (optional; without it the slower public preview API is used): comtradeplus.un.org
   - `DATAVERSE_API_TOKEN` (optional)

   ```
   export CONGRESS_API_KEY=...
   ```

   Do not write keys into `config.py`; the code reads them from the environment.

4. Run step 1, then the five commands of Route A (without the `cp` lines):

   ```
   python collect_model_data.py
   ```

   Downloads are cached for 30 days (`config.MODEL_CACHE_DAYS`); `--offline` uses only the cache, `--refresh` downloads again. The script writes `collection_report.txt`, which lists indicators that could not be computed and why.

Sources revise their published data from time to time, so Route B can give slightly different indicator values from those in `input/model_params.csv`. The paper's results are those of Route A.

## Input files (`input/`)

| File | Content | Source |
|---|---|---|
| `model_params.csv` | 20 indicators, 2000–2025 | The tables below and the databases in Section 4 of the paper |
| `energy_imports_manual.csv` | Chapter 27 and total imports; Special Trade System 2000–2014, General Trade System 2013–2025 | TurkStat |
| `gas_imports_manual.csv` | Natural gas imports by country | EMRA (Energy Market Regulatory Authority) |
| `tourism_arrivals_manual.csv` | Arriving visitors by nationality | Ministry of Culture and Tourism |
| `congress_bills.csv` | 100 Türkiye bills | congress.gov |
| `class_overrides.csv` | Hand coding of the bills, with reasons | Author |
| `key_events.csv` | 37 events and their sources | `source_url` column |

Columns of `model_params.csv`: `year`, `param` (K, B, P, p, kappa, W), `proxy` (indicator name), `value`, `unit`, `direction` (+ or −: whether the indicator raises or lowers the parameter), `source`, `status`.

## Output files (`output/`)

| File | Content | In the paper |
|---|---|---|
| `proxy_scores.csv` | 0–1 scores of the indicators (direction applied) | Section 5.1, step 1 |
| `param_index.csv` | Parameter indices I(t) | Section 5.1, step 2 |
| `calibration.csv` | Baseline values, K*, margin D, credibility share | Section 5, Figures 4 and 5 |
| `decomposition.csv` | Parameter contributions to the change in the margin | Section 6.2, Figure 6 |
| `required_shift.csv` | Level of P that brings the margin to zero | Section 6.3, Figure 7 |
| `validation.csv` | Annual credibility share and the chronology | Section 6.1 |
| `outside_option.csv` | Credibility by substitute level | Section 7, Figure 8 |
| `outside_option_required.csv` | Smallest required substitute A* | Section 7.2 |
| `scenarios_2027.csv` | Outcome probabilities of the 2027 scenarios | Section 8, Figure 9 |
| `range_sensitivity.csv` | Credibility shares when one baseline range is changed (20,000 draws) | Section 5.4 |
| `range_required_p.csv` | P index that brings the margin to zero under other ranges | Section 6.3 |
| `axis_sensitivity.csv` | 2027: comparable steps for each parameter | Section 8.4 |

In every output file the `version` column says which reading of B was used: `gozlenen_B` (observed B) or `potansiyel_B` (potential B).

## Column names and the paper's notation

Some column and value names are Turkish; their English meaning is given below.

| Column | In the paper | Meaning |
|---|---|---|
| `K_base`, `B_base`, `P_base`, `p_base`, `W_base` | K, B, P, p, W | Baseline values of the parameters |
| `kappa_base`, `kappa` | κ | Economic cost of punishment to Russia |
| `Kstar_base` | K* | Credibility threshold, P + (1 − p)L − pB, with L = 4 |
| `margin`, `margin_base` | D | Margin, K − K* |
| `d_margin` | ΔD | Change in the margin from the previous year |
| `c_K`, `c_P`, `c_p`, `c_B` | | Contributions to ΔD: ΔK, −ΔP, (L + B̄)Δp, p̄ΔB |
| `share_credible`, `inandirici` | | Share of draws with D > 0 (threat credible) |
| `share_ask_consent` | | Share of draws in which Türkiye asks for consent |
| `margin_p10`, `margin_median`, `margin_p90` | | Distribution of the margin across draws |
| `P_required`, `P_index_required` | P_req | P that brings the margin to zero, and its 0–1 index |
| `A_level`, `A_required_*` | A, A* | F-16 substitute and the smallest value that pushes the threat out of credibility |
| `rizali_devir` | | Consented transfer |
| `tek_tarafli_cikarma` | | Unilateral divestment |
| `statuko` | | Status quo |
| `kanal` | | Transfer channel: `alici_var` (buyer available) / `alici_yok` (no buyer) |
| `marj_medyan` | D_A | Median of the margin with the outside option in the scenario |

Scenario axis values in `scenarios_2027.csv`: `p` is `yuksek` / `orta` / `dusuk` (high / medium / low); `K` is `dusus` / `sok` (recovery / shock); `P` is `savas` / `ateskes` (war continues / ceasefire).

θ (reputational gain from punishing) has no indicator; it is set to θ = 0 in the calibration and has no column in the files.
