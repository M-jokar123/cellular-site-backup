# Manuscript and code correspondence

The reference site is Sito9 in Italy. The seven Italian site codes and 62 Slovak site codes follow the input tables. Units, definitions and restrictions are in [DATA.md](DATA.md). The public driver is [reproduce.py](reproduce.py). The logs in generated/ identify the stage of any failure.

| Manuscript item | Source and calculation |
| --- | --- |
| Table 1, related work | Literature classification. No simulated data. The cited works and criteria are in the paper. |
| Table 2, nominal settings | The site model, multisite kernels, experiment scripts and protocols under model/ implement the parameters. Methods use a 0.90 usable charge fraction and 0.95 discharge efficiency, giving 0.855 B deliverable kWh. |
| Figure 1 | diagram.py draws the shared bus, bidirectional stationary path and illustrative connection timeline. |
| Figure 2 | site_figures.py reads exact_one_call_benchmark.csv and Randomized_Request_Budget.csv in outputs/reference/. paper_checks.py recomputes the minimum tested capacity for each request budget. At 4.25 kWh, deterministic requests, requests avoidable in hindsight and randomized requests are 31.50, 22.59 and 29.13 per 100 outages. |
| Figure 3 | Table02_Technical_Substitution.csv and qualification_all_candidates.csv. The filename Table02 is an experiment export, not manuscript Table 2. Use five EVs for the service designs. A qualified policy takes precedence over unresolved rows at the same size. The stationary risk uses exact finite-law integration. |
| Section 6.1 | Risk_Matched_Policies.csv compares fixed 4 kWh hardware. Stationary_Exact_Grid.csv gives annual cost as capital plus 12 times mean episode cost. Resources continue through restoration. Cost_Horizon_Comparison.csv documents the effect of stopping the ledger early. Only the restoration-horizon definition is used for the study. |
| Figure 4 | Planning_Decisions.csv supplies panel (a). Panel (b) minimizes fixed_cost + frequency × episode_cost_upper over all qualifying EV candidates at the 10% tail share. All_Retained_Policies.csv is filtered to that panel. Window_Bound_Risks.csv and Window_Bound_Summary.csv cover panel (c). The code recomputes the lower binomial limits. |
| Figure 5 | model/transfer/analyze.py and figures.py compare the coarse stationary reference with the median smallest qualified hybrid capacity per site. The three unresolved stress searches remain unresolved. |
| Section 6.2 | fixed?.csv tests direct transfer. The 1,856 qualified historical candidates use only train, next and previous labels. The lower cost bound includes the refill term. outputs/scaled_assessment.csv tests the scaled battery at each actual size using the nominal experiment's 20,000 draws and 0.025/30000 error per upper limit. It is separate from the coarse transfer experiment. |
| Figure 6 | model/transfer/stress?.csv contains paired outcomes under independent and shared refusals. The 276 frozen designs were assessed on fresh draws. Dots denote combinations, not events. |
| Figure 7 | model/nominal/threshold.csv contains stationary grid sizes versus day-long probability for each risk ceiling. For Sito9 the 5% curve rises from 20 to 56 kWh between tail shares of 5.0 and 5.1%. |
| Table 3 | verify.py applies both risk constraints and minimizes the upper annual cost among tested EV designs. paper_checks.py reconstructs all four rows for both stationary benchmarks. check_workbook.py checks the 1,104 selections, including severity columns. |
| Appendix A | Analytical proofs in the paper. Numerical implementations include site_model.py, revised_engine.py and window_storage_bound.py in model/reference/repro/. |
| Appendix B | exact_small_reference.py evaluates 32 worlds and six battery sizes. Every deterministic tree is evaluated using the same physical integrator as the catalogue. A linear program and an independent two-policy mixture check validate randomized costs. Other checks use model/temporal/hybrid_replay.csv, outputs/dense.csv and the duration sensitivity tables. |

## Interpreting the experiment directories

The stationary benchmark in Figure 4 uses the single-site grid. Figure 5 uses the multisite coarse grid. Table 3 uses integer candidates and a separate continuous stationary comparison. Sharing a site code does not make these searches interchangeable. Policy 16 is the guarded lookahead in the dense search. The policy numbers in the independent single-site catalogue are local to that experiment.

The public check recalculates statistics from released data. It cannot infer whether a measurement was recorded correctly or validate the scenario assumptions. Confidential event logs, raw readings, simulated individual schedules and generated banks are excluded. The code never fetches a replacement dataset.

## Release verification

The following checks used authorized inputs off-repository. These files are excluded from the public run.

| Scope | Verification performed |
| --- | --- |
| Main 24-hour study | Regenerated the 1,649 initial and 348 boundary records using 8,000 empirical and 4,000 day-long evaluations per candidate. All fields in the five candidate files and 276 stationary reference rows matched the archived tables. The 23,964,000 evaluations share simulated worlds. |
| Nominal policy comparison | Re-evaluated all 828 reported sizes on 20,000 assessment realizations each, checking risk, request, acceptance, energy, cost, shortfall and duration statistics. This check conditions on the selected sizes. |
| Scaled and dense searches | Re-evaluated all 276 scaled designs using the nominal draws and enumerated 1,056 size-policy rows for the six-site subset. The deadline and lookahead cost bounds averaged EUR 500.2 and 500.6 per year. |
| Sito9 | Recomputed the one-call curve, 57,912 empirical stationary atoms, fixed-capacity policy comparisons, the retained non-inherited nominal service designs and four selected 10% designs. Repricing the archived candidate table reproduced 7,776 tariff sensitivity rows. The complete historical policy search was not repeated. |
| Duration sensitivity | Recomputed 928 coarse candidate records and stationary duration sensitivities for six sites. A positive margin against stationary capital alone was verified for each of the 24 combinations under each alternative law, with the overall limit only. |

These checks do not constitute an independent field validation. The site-by-site transfer search, shared-refusal draws, temporal replay and full window LP ensemble were checked from their archived aggregates rather than rerun from the individual observations. No private inputs are needed for the published aggregate checks.
