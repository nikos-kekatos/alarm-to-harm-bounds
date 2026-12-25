# Software latency of the load-frequency threshold monitors

Measures D = t_c - t_a for the instantaneous threshold monitors of E3
(|Δf1| > 0.05 Hz, |Δf1| > 0.1 Hz, |ACE1| > 0.05 pu, |ΔPtie| > 0.02 pu), sampled at
20 Hz, through a broker, a real RV engine and a safe-mode trigger sink.

- t_a: `time.time_ns()` in the publisher immediately before the publish call of the
  first violating sample of an episode;
- t_c: `time.time_ns()` in the sink callback when that sample's verdict arrives.

All components run as containers on one Docker Desktop VM, so every timestamp is
read from the same Linux kernel clock.

## Files
| file | role |
|---|---|
| `gen_episodes.py` | builds `trace/episodes.json` from the E3 worst-case witnesses (`code/slack.py`, `code/lfc.py`) |
| `publisher.py` | wall-clock paced replay of the episodes (stream 0, 20 Hz); `--mode bg` = benign background streams |
| `monitor.py` | monitor node: broker -> engine process (RTLola / MonPoly / TeSSLa) -> verdict publish |
| `fabric_gateway.py` | RV-Fabric relay MQTT QoS 1 -> durable outbox (WAL + fsync) -> JetStream |
| `sink.py` | safe-mode trigger sink, stamps t_c |
| `specs/` | `lfc.lola` (RTLola), `lfc.sig` + `m_*.mfotl` (MonPoly), `lfc.tessla` (TeSSLa 2.1) |
| `run_config.sh` | one configuration (containers up, replay, logs, teardown) |
| `run_all.sh` | the 19-configuration campaign |
| `extract.py` | joins publisher log, sink log and ground truth -> `runs/<cfg>/events.json`, with checks |
| `analyze.py` | statistics, P(D > σ) per E3 row, figure, table -> `../results/e4_latency_*` |
| `docker/Dockerfile` | `rv-latency` image = `hierarchical_rv-monitor` + nats-py, paho-mqtt |

## Reproduce
```
open -a Docker                                       # Docker Desktop must be running
docker build -t rv-latency:latest docker           # needs hierarchical_rv-monitor:latest, nats:2, eclipse-mosquitto:2
python3 gen_episodes.py                  # trace/episodes.json (reads ../results/e3_slack.json)
N=500 ./run_all.sh > runs/run_all.log 2>&1           # about 2 h; one container set per configuration
python3 analyze.py                       # results/e4_latency_{stats,risk}.json, _cdf.pdf, _table.tex
```
Single configuration: `./run_config.sh NAME ENGINE TRANSPORT CLOSE BG_STREAMS N`, then
`python3 extract.py runs/NAME`.

## Versions (as run, 2026-10-07)
Apple M4 Pro, 12 cores, 24 GB, macOS 15.3.2; Docker Desktop engine 28.1.1, VM kernel
6.10.14-linuxkit, 12 vCPU, 7.65 GiB. Python 3.10.20 in the containers, nats-py 2.15.0,
paho-mqtt 2.1.0. nats-server v2.14.5 (`nats:2`, `-js`), mosquitto 2.1.2
(`eclipse-mosquitto:2`). rtlola-cli 0.1.2; MonPoly development build (bitbucket master as
built into `hierarchical_rv-monitor` on 2026-08-03, image
sha256:cd98197495860746bbc129b073cf8c1d613f00b3e966f38d0bef8a6fa1780fcd); TeSSLa 2.1.0
on OpenJDK 21.0.11.

Engine invocations (persistent online processes, as in
`hierarchical-rv-rtlola/correlator_monitor.py`):
```
stdbuf -oL -eL rtlola-cli monitor --online --stdin --verbosity outputs specs/lfc.lola
monpoly -sig specs/lfc.sig -formula specs/m_<mon>.mfotl        # one process per property
tessla interpreter specs/lfc.tessla
```

## Note on run labels
The `config.txt` files in `runs/fabric_{monpoly,rtlola,tessla}_bg200/` carry the stale labels
`fabric_<engine>_bg100` and `bg=5` (background streams). The measured background rate is 200.0 msg/s in each of the three runs
(`runs/fabric_*_bg200/bg.log`: `"rate": 200.0`), and `../results/e4_latency_stats.json` and the
paper use 200 msg/s. The raw run files are kept unchanged as recorded.

The repository holds the joined events of each run (`events.json`). The raw publisher and sink logs,
which `extract.py` reads, are written when a configuration is run.

## Repeated runs
`run_replicates.sh` repeats three configurations (`nats_{rtlola,monpoly,tessla}_bg2k`) five times in random order, with new
containers for every run. `run_replicates_named.sh` repeats the configurations named in `ONLY`.
```
docker build -t hierarchical_rv-monitor:latest docker/base   # engines
docker build -t rv-latency:latest docker                   # broker clients
REPS=5 N=500 ./run_replicates.sh                             # about 1.5 h
ONLY="nats_monpoly_nt_idle nats_tessla_nt_idle" REPS=3 N=250 ./run_replicates_named.sh   # about 20 min
python3 ../code/latency_replicates.py
```
Versions of the repeated runs (2026-12-25): rtlola-cli 0.1.2, TeSSLa 2.1.0 on OpenJDK 21.0.13, MonPoly master at commit
adf23484, Python 3.10.22, nats-py 2.15.0, nats-server 2.14.5, on the same host as the single runs.

## Temperature monitor of the feeder
`feeder/` measures the alarm "hottest line above 65 C, sampled every 2 s" on the core NATS path: 80 feeders, 2,000 background
messages per second, five runs per engine in random order. `feeder/gen_episodes.py` builds `feeder/episodes.json` from simulated
attacks that reach the conductor limit, `feeder/plan.py` holds the schedule, and `feeder/extract.py` stops on a missing or false alarm.
```
REPS=5 N=29 ./feeder/run_feeder.sh      # about 1.7 h, after a short test of each engine
python3 ../code/latency_feeder.py
```
