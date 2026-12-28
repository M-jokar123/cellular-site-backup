# Simulation workflow for authorized data holders

Use the repository root command `python reproduce.py` for the public workflow. The simulations below need the original observations. Run these scripts in an isolated working copy outside version control. They generate sensitive intermediate files and overwrite working results. Use Python 3.12 with the root requirements, Linux or WSL, Bash and sufficient resources for repeated 20,000- and 50,000-event assessments. Retain the original ordering of sites, events and days for seeded replay.

## Reference site in Italy

Place the authorized Sito9.csv and data.csv in model/reference/private/ in the working copy only. The site input uses Data, SETTORE and Energy Consumption. The outage file uses date, time and length. The loader constructs the chronological split. To check the selected capacities and the exact one-call curve against the public exports, run from the root:

```bash
python model/reference/repro/recheck_designs.py
```

The nominal recheck evaluates the selected service designs except those inheriting the exact stationary solution. The stress recheck evaluates the four selected 10% designs at 12 events/year. For the complete search and comparison sequence:

```bash
cd model/reference
python repro/revised_nominal_study.py
python repro/revised_tail_study.py
python repro/exact_stationary_reference.py
python repro/revised_comparisons.py
python repro/window_bound_study.py
cd ../..
```

The calculations write to model/reference/evidence/. The exact stationary grid replaces the initial simulation-based stationary estimate. For Figures 3–4 use the resulting clarity/exact_stationary tables and the window bound, as specified in REPRODUCTION.md. The single-site engine in repro/revised_engine.py records first failure, stops new calls and continues energy, commitment and unmet-load accounting until grid restoration. The prefix ledger is retained for comparison only. The exact two-EV public experiment passes a decision-tree rule into this same integrator.

## Multisite inputs

- demand.npz contains one numeric array per site of shape (complete days, 96) in kW. Keys include IT_Sito9 and SK_SK1. The first 24 days are used for each Italian site. SK_RU045 keys are alternative load definitions and are excluded from the main site set.
- events.csv contains 2,413 ordered pairs of start_hour and duration_h in decimal hours. Do not separate start times from their durations.
- For reconstruction from normalized counters see [prepare_inputs.py](prepare_inputs.py) and [DATA.md](../DATA.md). The multisite scripts take their own local copies of demand.npz and events.csv. Keep the matching stationary and site summary tables supplied in each directory.
- Place both files in model/nominal, model/transfer and model/daylong. Each experiment generates its own banks. Context indices 0 through 3 are residential, workplace, commercial and mixed. The nominal and day-long samplers generate ten latent EV records per draw and evaluate the first five. Transfer generates five. Do not interchange these draws.

From the root of the authorized copy:

```bash
bash model/nominal/replay.sh
bash model/transfer/replay.sh
bash model/daylong/replay.sh
```

In model/nominal, recheck.py assesses the 828 reported sizes, recheck_scaled.py evaluates 276 scaled sizes directly and enumerate_subset.py exhausts the restricted 24-case grid. These can be run after `mkdir -p banks && python banks.py` without running the entire nominal search. Concatenate enumerated0–3.csv for the dense table and long0–3.csv for the alternative-duration candidates. Stationary shapes come from stationary_check.py. The main 1 kWh comparison uses ONLY model/daylong/results.csv, boundary0–3.csv and reference.csv. The root check always reads its frozen copies under outputs/.

Temporal replay additionally requires profiles.npz (keys Sito1, Sito3, Sito4, Sito6, Sito7, Sito8 and Sito9, each 32 by 96 in kW), outages_historical_test.csv (637 rows with day, start_hour and duration_h), the two multisite inputs and the nominal banks/tables.npz in model/temporal. Run check.py then hybrid.py inside that directory.

## Numerical conventions

Energy is in kWh, power in kW, time in hours and annual cost in EUR. The site engine and multisite kernels have different output layouts. In the single-site engine, zero-based columns 9–11 contain grid refill, unmet energy and interruption duration. In the nominal and day-long kernels they contain unmet energy, interruption duration and first failure time, while column 1 contains grid refill. The transfer kernel stores the first nine fields only. Use the corresponding aggregation code for each module.
