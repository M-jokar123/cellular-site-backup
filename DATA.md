# Data sources and field definitions

## Public source

P. Lehoczký, M. Turcsány, L. Krajčovičová, F. Zatroch, M. Kajan and M. Galinski. *Performance Management Counters from Live 5G, 4G and 2G Radio Access Network*. Zenodo, [10.5281/zenodo.17815388](https://doi.org/10.5281/zenodo.17815388).

Download **Dataset 03** from the [original record](https://zenodo.org/records/17815388). Follow the record's terms and citation instructions. No raw Slovak files are mirrored here.

The study retained 62 three-sector sites with positive, finite readings across six bands for at least 90% of 7,968 quarter-hours. Each shared radio was counted once per sector, with three baseband units per site. For a 15-minute interval, divide total energy in Wh by 250 to obtain mean kW. The main Slovak load excludes cooling. Only complete calendar days were sampled (54–82 per site), with daily profiles repeated across midnight. A sensitivity case replaces baseband demand by 0.45 kW. The provider-to-cache extraction step is unavailable. The aligned-cache transformation is supplied. The Zenodo files alone cannot regenerate the complete study inputs.

## Confidential inputs

**Italian site telemetry.** The seven site codes are Sito1, Sito3, Sito4, Sito6, Sito7, Sito8 and Sito9. The original telemetry is confidential and excluded. Sito9 is the reference site in Italy. The design sample uses the first 24 days and temporal replay uses the last eight. Hourly power is summed across the carrier and sector shares, with 0.45 kW added for auxiliaries. Daily curves are interpolated periodically to quarter-hour boundaries. For related measurement methodology see [Vallero et al., ICC 2025](https://doi.org/10.1109/ICC52391.2025.11161158). That publication is not a download link for the private traces.

**Italian outage records.** The incident-level data for 2014–2018 are restricted. No public download is provided. Of 20,715 records, 19,240 had positive duration. Grouping by date, onset and duration yielded 3,050 incident proxies. The split on 15 January 2018 produced 2,413 design and 637 later events. Outage samples are drawn independently of load days. The incident log does not identify a measured annual rate for each studied site.

Access to restricted records requires permission from the respective data holders. The authors cannot grant access through this repository.

## Simulated inputs and parameter sources

- Workplace visits use the eight-component mixture in [Opoku and Jochem (2026), Table A2](https://doi.org/10.3390/en19010042). The daily presence probability of 5/7 is a study assumption.
- Residential and commercial schedules, the mixed population, consent and payment scenarios are simulation assumptions. There is no measured driver-response dataset.
- Vehicle size, travel consumption, speed and preparation assumptions draw on [Kikuta et al. (2024), Section 4](https://arxiv.org/abs/2404.02448). Transfer time and conversion efficiencies are study assumptions. The model uses a 3.6 kW AC output and a 3.42 kW limit at the bus.

## Released tables

| File in outputs/ | Unit of observation |
| --- | --- |
| nominal_minimum.csv | 828 selections, one per site, context and dispatch rule |
| results.csv and boundary0.csv through boundary3.csv | 1,997 stress candidates in total, including additional boundary assessments |
| reference.csv | Stationary benchmarks for each site and day-long limit |

- Site and context form the comparison key. Contexts are residential, workplace, commercial and mixed. Policies 0, 1, 8 and 11 denote parked only, immediate request, 75% threshold and reserve deadline. Local denotes parked-only support. Hybrid permits both parked and on-call access.
- B, B0, Bstat and Bcont denote capacity in kWh. Calls and acceptances are means per outage. Energy is in kWh and duration in hours. Cost fields are EUR/year.
- Risk fields are fractions. In the stress tables, emp and long denote estimated interruption probabilities in the empirical and 24-hour strata. shortU and longU are the corresponding upper bounds. U combines them with weights 0.9 and 0.1. cap = 1 imposes no additional day-long restriction.
- costU is the upper annual cost bound for a candidate. Cstat and Ccont are the stationary benchmark costs on the discrete grid and with continuous sizing. Workbook margins are fractions. The console reports percentages.
- longEENS and longEID average energy shortfall and interruption duration over the entire 24-hour stratum, including zero shortfalls. Model outputs are not measured individual outages.

## Preparation of aligned inputs

The three-sector filter uses six aligned bands from Dataset 03 (GSM 900, LTE 700/800/1800 and NR 2100/3500 MHz). The source is external. No raw Slovak counters or processed demand profiles are included. The study's intermediate cache preserves the ordering of shared radio and baseband channels. The cache's band indices are not a frequency sort. Do not assign frequencies to indices by alphabetical order.

The retained transformation in model/prepare_inputs.py takes a private source directory and a new destination outside the repository. The source contains Sito1, Sito3, Sito4, Sito6, Sito7, Sito8 and Sito9 as CSV or XLSX, outages_design.csv from the reference loader and an aligned cache directory. Each of band0.npy through band5.npy has dimensions (sites, 3 sectors, 7968 quarter-hours, counters). Channels 0 and 1 are radio and baseband energy in Wh. lut.npy maps the first dimension to site codes. Radio counters are summed over the three sectors for cache indices 0, 1 and 2. Baseband counters are read once per site for indices 0, 2 and 5. The first interval and last 95 intervals are excluded to align complete days. The script checks IDs and mean loads against the original summaries. Conversion from provider exports to the aligned six-band cache is outside this distribution.

## Additional released summaries

- scaled_assessment.csv records direct assessment of 276 scaled designs. The nominal sample and error allocation must be used for this comparison.
- dense.csv contains the 24-case grid enumeration for immediate, threshold, deadline and guarded lookahead dispatch.
- duration_candidates.csv and stationary_shapes.csv contain conditional risk estimates for three duration laws. The analysis uses the same upper endpoint cost for every law.
- outputs/reference/ contains only design-, capacity-, policy- and context-level results for the Sito9 calculations. No dates, original meter readings or individual interruption records are included.
