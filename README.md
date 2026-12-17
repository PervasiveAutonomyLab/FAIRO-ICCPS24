# FAIRO

**FAIRO: Fairness-aware Sequential Decision Making for Human-in-the-Loop CPS**  
Tianyu Zhao, Mojtaba Taherisadr, Salma Elmalaki — *ICCPS 2024*

This repository contains the FAIRO experiments:

1. **Smart home** (shared numerical global action) — MATLAB/Simulink + Options RL  
2. **Water distribution** (shared global resource) — MATLAB/Simulink + Options RL  
3. **Categorical / smart education** (shared categorical action) — offline simulator  

## Requirements

- Python **3.9+** (tested with 3.12; prefer ≤3.12 for `gym`/`torch` compatibility)
- MATLAB/Simulink (for house & water HITL loops)
- See [`requirements.txt`](requirements.txt)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## MATLAB models

| App | Path |
|-----|------|
| House | [`matlab/house/House_Model_03_02_2023.slx`](matlab/house/House_Model_03_02_2023.slx) |
| House data | `matlab/house/modified_sldemo_househeat_data.m` (+ `.mat`, `generator.mat`) |
| Water | [`matlab/water/`](matlab/water/) (`Shared.slx`, `watertank_no_RL.slx`, `watertankscheduling.slx`, …) |

The Python controller listens on **`localhost:8081`**. Start the Python server first, then run the Simulink model (TCP client).

Extended from MathWorks [thermal house](https://www.mathworks.com/help/simulink/slref/thermal-model-of-a-house.html) and water-distribution examples.

## Quick start

### House (FAIRO Options RL)

```bash
python scripts/run_house.py --method options
# baselines: --method rr | avg | single_dqn
```

Then open `matlab/house/House_Model_03_02_2023.slx` and start simulation.

### Water

```bash
python scripts/run_water.py --method options
```

Open a model under `matlab/water/`.

### Categorical (offline, no MATLAB)

```bash
python scripts/run_categorical.py --method options --steps 2000
```

## Methods

| `--method` | Description |
|------------|-------------|
| `options` | **FAIRO** — Options framework + per-option DQN |
| `rr` | Round-robin baseline |
| `avg` | Mean / median preference baseline |
| `single_dqn` | Single DQN over all weight adjustments |

## Package layout

```
src/fairo/
  core/       # fairness utils, DQN, RunContext
  bridge/     # asyncio TCP ↔ Simulink
  methods/    # options, rr, avg, single_dqn
  apps/       # house, water, categorical
matlab/       # Simulink models
scripts/      # CLI entry points
experiments/outputs/  # run artifacts (gitignored)
```

## Citation

```bibtex
@inproceedings{zhao2024fairo,
  title={FAIRO: Fairness-aware Sequential Decision Making for Human-in-the-Loop CPS},
  author={Zhao, Tianyu and Taherisadr, Mojtaba and Elmalaki, Salma},
  booktitle={ACM/IEEE International Conference on Cyber-Physical Systems (ICCPS)},
  year={2024}
}
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
