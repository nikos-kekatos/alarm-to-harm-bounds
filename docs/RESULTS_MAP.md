# Results map

Scripts are in `code/`, `code/feeder/` and `latency/`; result files are in `results/`.
The names `tab:...` are the labels printed inside the table files.

| paper item | script(s) | result file(s) |
|---|---|---|
| Table tab:lfc-thit (time to harm) | `run_e2_lfc_ramp.py` (uses `run_e2_lfc.py`) | `e2_lfc_ramp.json` |
| Table tab:lfc-grc (generation-rate constraint) | `run_e2_lfc_grc.py`, `check_grc_sim.py` | `e2_lfc_grc.json`, `e2_grc_simcheck.json` |
| App. tables tab:lfc-slack, tab:lfc-slack-eps; RQ2 | `run_e3_slack.py`, `extend_e3_slack.py`, `certify_e3_slack.py`; `run_e3_slack_eps.py` (via `run_e3_eps005.sh`), `compare_e3_eps.py`, `summarize_e3_eps.py` | `e3_slack.json`, `e3_slack_eps005.json`, `e3_eps_compare.json`, `e3_eps_summary.json` |
| Tables tab:lfc-thit, tab:lfc-grc, tab:lfc-slack, tab:lfc-slack-eps (LaTeX) | `make_tables.py` | `tab_lfc_*.tex` |
| Table tab:lfc-postmit, RQ1 and RQ3 counts | `postmit.py` (via `run_postmit.sh`), `summarize_r1.py` | `e7_postmit_eps0.json`, `e7_postmit_eps005.json`, `r1_summary.json`, `tab_lfc_postmit.tex` |
| Irrecoverable scenarios under the GRC | `r2_grc_committed.py`, `summarize_r2_grc.py`, `r3_grc_disconnect.py`, `r3_grc_pulse.py`, `r3_grc_pulse_trace.py` (via `run_checks_grc.sh`) | `r2_grc_committed.json`, `r2_grc_summary.json`, `r3_grc_*.json` |
| Blindness witnesses replayed on the GRC plant | `s1_grc_blind.py` | `s1_grc_blind.json` |
| Reduced-threshold witnesses of the irrecoverable scenarios on the GRC plant | `s2_grc_margin.py` | `s2_grc_margin.json` |
| Windowed ROCOF harm, sensitivity analysis (Table tab:s2-sens) | `s2_rocof_window.py` | `s2_rocof_window.json` |
| Budget under isolation for ramp-limited and held-setpoint attacks, sensitivity analysis (Table tab:s2-sens) | `s2_ramp_hold_post.py` | `s2_ramp_hold_post.json` |
| Table tab:s2-sens and its counts | `s2_summarize.py` | `s2_summary.json`, `tab_s2_sensitivity.tex` |
| Order check of Prop. prop:postorder | `s2_order_check.py` | `s2_order_check.json` |
| ROCOF row of Table tab:lfc-grc explained | `s1_grc_rocof_decomp.py` | `s1_grc_rocof_decomp.json` |
| Background imbalance (disturbance-only reach) | `r2_noise_reach.py` | `r2_noise_reach.json` |
| Silence-margin check | `r3_margin.py` | `r3_margin.json` |
| Persistence (k-of-n) monitors | `r3_kofn.py`, `summarize_r3_kofn.py` | `r3_kofn.json`, `r3_kofn_summary.json` |
| Continuous-time crossing | `check_continuous.py` | `e2_continuous_check.json` |
| Latency block bounds (RQ3) | `latency_block.py`, `trace_checks.py` | `e4_latency_block.json`, `e4_trace_checks.json` |
| Latency table and figure (RQ3) | `../latency/analyze.py` | `e4_latency_stats.json`, `e4_latency_table.tex`, `e4_latency_cdf.pdf` |
| Repeated runs, Table tab:latency-rep | `latency_replicates.py`, `latency_blocklen.py` | `e4_latency_replicates.json`, `e4_latency_blocklen.json`, `tab_latency_replicates.tex`, `tab_latency_runs.tex`, `tab_latency_scenarios.tex` |
| Temperature monitor of the feeder on the stack, Table tab:latency-feeder | `latency_feeder.py`; runs by `../latency/feeder/run_feeder.sh` | `e4_latency_feeder.json`, `tab_latency_feeder.tex` |
| Lower bound without explicit completion | `latency_lower.py` | `e4_latency_lower.json` |
| Table tab:latency-decisive | `s1_latency_decisive.py` | `s1_latency_decisive.json`, `tab_s1_latency_decisive.tex` |
| Feeder tables tab:feeder, tab:feeder-slack | `feeder/run_e5_feeder.py`, `feeder/run_e5_slack.py`, `feeder/run_e5_slack_thermal.py`, `feeder/run_e5_cosim.py`, `feeder/validate.py`; LaTeX by `feeder/make_e5_table.py` | `e5_feeder_*.json`, `e5_feeder_table.tex`, `e5_feeder_slack_table.tex` |
| Thermal budget under isolation | `feeder/r3_thermal_post.py`, `feeder/thermal_bound_certified.py` | `r3_thermal_post.json`, `e5_thermal_bound_certified.json` |
| Table tab:insurance | `make_insurance_table.py` | `e6_insurance.json`, `tab_insurance.tex` |
