# alarm-to-harm-bounds

Code, specifications and results for bounds on the time that a runtime monitor leaves
between its first violating sample and physical harm. The repository contains:

- the time to harm of amplitude- and ramp-limited attacks on linear plants;
- the alarm-to-harm margin of threshold monitors, bounded from both sides by linear
  programs, with and without disconnection of the attacker;
- two case studies, a two-area load-frequency benchmark and the IEEE 33-bus feeder;
- the software latency of RTLola, MonPoly and TeSSLa monitors on a message broker.

| Folder | Content |
|---|---|
| `code/` | bounds, load-frequency experiments, table generators |
| `code/feeder/` | distribution feeder: model, slack, AC co-simulation |
| `latency/` | latency harness, monitor specifications, replay trace, measured events |
| `results/` | result files (JSON) and generated tables (LaTeX) |
| `docs/RESULTS_MAP.md` | script and result file behind each table |

In the code and the result files, "slack" means the alarm-to-harm margin.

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

The latency measurements need Docker and a base image with the three engines, which is not
part of this repository. `latency/README.md` lists the engine versions and the commands. The
measured events of all 19 configurations are in `latency/runs/`.

## Data

All inputs are model parameters and public test networks. The repository contains no
personal data. The 33-bus feeder data are provided by pandapower.

## Licence

MIT, see `LICENSE`.
