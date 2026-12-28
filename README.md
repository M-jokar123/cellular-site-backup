# Sizing Stationary Batteries for Cellular Site Backup with Parked and On-Call Electric Vehicles

Mohammad Reza Jokar, Greta Vallero, Daniela Renga and Michela Meo

This repository supports the 69-site study of battery capacity, request timing and the cost of protecting cellular sites during prolonged grid outages. The figure and table numbers refer to the 16-page review manuscript. The earlier title on the review PDF is *Stationary and Mobile Batteries for Cellular Backup under Uncertain Outage Durations*. Both titles refer to the same experiments.

## Reproduce the results

Use a clean checkout and Python 3.12. Run the following in the repository root. After installation, the workflow runs offline and needs no data credentials.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

A successful run ends with **PASS | public checks complete**. The first run compiles numerical routines. See `generated/` for seven vector figures, Table 3, the exact two-EV comparison and individual logs. The original data tables remain unchanged. The diagram uses Liberation Sans when available. Font substitution can change the layout slightly.

The workflow checks archived input hashes, repeats candidate selection from the supplied aggregate tables, checks every row of the [results workbook](JES_Results.xlsx), reconstructs all seven figures and computes the exact two-vehicle comparison from its finite probability law. It also runs a small synthetic example. For a standard-library-only check of the headline comparisons, run `python verify.py` and compare against [expected.txt](expected.txt).

**Scope.** The public run recomputes results from aggregate model outputs. It does not simulate the original Italian measurements or reconstruct private events. The two-EV benchmark runs from first principles. The synthetic example is a software check and is excluded from all paper results. See [the reproduction map](REPRODUCTION.md), [data provenance](DATA.md) and [authorized simulation instructions](model/README.md).

## Reading the results

The 69 measured site profiles are each combined with four simulated access contexts. These 276 cases share inputs and are not independent field observations.

| Comparison | Result |
| --- | --- |
| Reserve deadline vs immediate dispatch | 71.65% fewer requests and 0.90 kWh higher stationary capacity on average |
| Overall interruption limit of 5% | 276 of 276 cases with positive cost margins |
| Additional 5% limit within day-long outages | 65 of 276 positive margins, including 63 with parked support alone |
| Same two constraints with a continuous stationary benchmark | 54 of 276 positive margins |

The request comparison uses empirical outage durations at each rule's smallest qualified tested capacity. The last three comparisons assume 12 outages per year, with 10% lasting 24 hours. Unless stated otherwise, the stationary benchmark uses a 1 kWh grid. Positive margins establish savings under the model. A nonpositive margin leaves the ordering unresolved.

## Attribution

Cite the manuscript and identify the repository commit used for the analysis. Cite the original data providers separately when using their data. Correspondence: Mohammad Reza Jokar (mohammadreza.jokar@polito.it).
