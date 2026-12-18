# Credible Threats and the Price of Consent: Türkiye's S-400/F-35 Dilemma — data files

This repository holds the input files from which every number in the paper was produced, and the output files that contain all of its results. Checking a result does not require running code: comparing the relevant row of an output file with the figure or table in the paper is enough. The steps of the calculation are in Section 5 of the paper.

Random draws (5,000 Monte Carlo draws) use fixed seeds; the calculations gave identical results on two different computers.

## Folders

```
input/    data read by the model
output/   results produced by the model
```

## Input files (`input/`)

| File | Content | Source |
|---|---|---|
| `model_params.csv` | 19 indicators, 2000–2025 | The tables below and the databases in Section 4 of the paper |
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
