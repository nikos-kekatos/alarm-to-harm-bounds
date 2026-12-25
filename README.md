# alarm-to-harm-bounds

Code, specifications and results for bounds on the time that a runtime monitor leaves
between its first violating sample and physical harm. The repository contains:

- the time to harm of amplitude- and ramp-limited attacks on linear plants;
- the safe response budget of threshold monitors, bounded from both sides by linear
  programs, under ideal mitigation and under isolation of the attacker;
- two case studies, a two-area load-frequency benchmark and the IEEE 33-bus feeder;
- the software latency of RTLola, MonPoly and TeSSLa monitors on a message broker.

| Folder | Content |
|---|---|
| `code/` | bounds, load-frequency experiments, table generators |
| `code/feeder/` | distribution feeder: model, budgets, AC co-simulation |
| `latency/` | latency harness, monitor specifications, replay trace, measured events |
| `results/` | result files (JSON) and generated tables (LaTeX) |
| `docs/RESULTS_MAP.md` | script and result file behind each table |

The code and the result files use short names for the quantities:

| Name in code and results | Meaning |
|---|---|
| `slack`, `G` | safe response budget under ideal mitigation |
| `post`, `sigma_post`, `g_post` | budget under isolation of the attacker |
| `committed` | irrecoverable under isolation at the first violating sample |
| `credit` | budget larger than the external delay |
| `eff-mitigation` | ideal mitigation |
| `closing` | the monitor node marks each sample as complete |

## Installation

Python 3.14 with the packages in `requirements.txt`:

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Reproduction

`./reproduce.sh` takes about one minute. It works in a temporary copy, recomputes the
time-to-harm sweep, regenerates the tables from the stored results and compares both with
the files in `results/`.

`./reproduce.sh --full` recomputes the linear programs of both case studies. It takes
several hours with four workers. It runs the scripts that produced the stored results, in a
temporary copy.

The latency measurements need Docker. `latency/docker/base/Dockerfile` builds the base image with the three engines. `latency/README.md` lists the engine versions and the commands. The
measured events of all 19 configurations are in `latency/runs/`, and the repeated runs of five of them in
`latency/runs/rep01/` to `rep05/`. The same folders hold the runs of the feeder's temperature monitor (`feeder_*`).

## Data

All inputs are model parameters and public test networks. The repository contains no
personal data. The 33-bus feeder data are provided by pandapower.

## Licence

MIT, see `LICENSE`.
