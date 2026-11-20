# EvoMind AI

How does a **hand-written Genetic Algorithm** compare with **backpropagation** when both optimize the weights of the *same* small neural network? And does the GA beat plain **random search**?

- **Data:** scikit-learn `load_digits`: 1,797 8×8 handwritten digits, 10 classes, stratified 60/20/20 split (1077 / 360 / 360).
- **Network:** 64 → 16 (ReLU) → 10, **1,210 parameters**, fixed architecture.
- **GA:** written from scratch in NumPy (no DEAP). The population is one `(pop_size, 1210)` matrix, and all individuals are evaluated in a single batched PyTorch forward pass.
- **Fair comparison:** the same split and network for every method, 5 seeds each. Compute is counted in **sample forward passes**, and the test set is used only for the final score.

## Quick start

Requires Docker Desktop.

```bash
docker compose build          # once, or after changing requirements.txt / Dockerfile
docker compose up             # dashboard at http://localhost:8501
```

Command line (the project folder is mounted, so outputs land in `results/` on your machine):

```bash
docker compose run --rm app python -m src.run_experiment ga --seeds 0 1 2 --pop_size 50 --generations 600
docker compose run --rm app python -m src.run_experiment backprop --lr 0.01
docker compose run --rm app python -m src.run_experiment random
docker compose run --rm app python -m src.study                 # every study, ~10 min
docker compose run --rm app python -m src.study compare crossover
docker compose run --rm app pytest
docker compose run --rm app python -m src.data                  # dataset summary + sample digits
```

Run `python -m src.run_experiment ga --help` to list every setting.

## Dashboard

Sidebar pages, each with its own URL (`/run`, `/compare`, `/studies?study=crossover`, `/runs`). The design is adapted from `../artcraft-design.md`: a near-black stage, white Inter type, hairline borders, and a pointer-reactive dot-field hero. Colour is used only for chart data (`.streamlit/config.toml`, CSS in `dashboard/app.py`).

| Page | What it shows |
|---|---|
| Overview | Headline results, dataset, network, sample digits, how each GA step works |
| Run experiment | Settings on the left (advanced ones folded away, limits enforced per field). A progress bar plus live loss and validation-accuracy charts on the right. Then the final metrics and predictions on test digits |
| GA vs backprop | The main comparison: table, test accuracy ± std, validation accuracy vs compute |
| GA studies | One-variable-at-a-time studies, each with the same views |
| Saved runs | Every single run in `results/runs`, its settings and curves, CSV export |

## How the GA works

| Step | Implementation (`src/ga.py`) |
|---|---|
| Individual | A vector of all 1,210 weights and biases. Initialized with He scale for the hidden layer, LeCun scale for the output layer, and zero biases |
| Fitness | −(mean cross-entropy on the training set); higher is better |
| Selection | Tournament of size 3 |
| Crossover | **Neuron-level** (default): each hidden unit's incoming weights, bias and outgoing weights come from one parent. *One-point* and *none* are available for comparison |
| Mutation | Each gene gets N(0, σ) noise with probability 0.05; σ decays exponentially from 0.1 to 0.01 |
| Elitism | The best 2 individuals are copied unchanged, so the best training loss never increases |
| Result | The best individual by **validation** accuracy seen during the run |

**Random search** samples fresh individuals from the same initialization with the same budget.
**Backprop** uses Adam (lr 1e-3, batch size 32), up to 50 epochs, with early stopping after 10 epochs without validation improvement.
**Compute:** GA and random search = population × (generations + 1) × 1,077. Backprop ≈ 3 × epochs × 1,077, because a backward pass costs about two forward passes.

## Results

These are 5 seeds per row. Test accuracy is mean ± std. Times were measured on a laptop i5-11260H, CPU only, inside Docker. Every row in a study keeps the GA defaults except the one setting being changed.

### GA vs backprop vs random search (default settings)

| Method | Test accuracy | Compute (sample forwards) | Time |
|---|---|---|---|
| Backpropagation | 94.5% ± 2.2 | 1.4 × 10⁵ | 1.0 s |
| Genetic Algorithm | 91.6% ± 1.7 | 3.2 × 10⁷ | 5.0 s |
| Random search | 24.8% ± 3.9 | 3.2 × 10⁷ | 6.0 s |

### GA studies

| Study | Variants → test accuracy |
|---|---|
| Crossover type | neuron **91.6%** · one-point 89.1% · none 80.3% |
| Population at a fixed 30k-evaluation budget | 25×1200 93.8% · **50×600 94.7%** · 100×300 91.6% · 200×150 85.6% |
| Mutation rate | 0.01 84.4% · 0.05 91.6% · **0.2 93.3%** |
| Mutation σ | 0.1 fixed **92.1%** · 0.1 → 0.01 91.6% · 0.03 fixed 90.1% |
| Crossover probability | 0.0 80.9% · 0.3 89.3% · 0.7 91.6% · **1.0 92.4%** |
| Generations | 100 74.3% · 300 91.6% · **1000 95.0%** (1.1 × 10⁸ compute, 10.6 s) |

### What the results show

- **Selection and variation do the work.** Random search with the GA's full budget reaches only ~25%. The GA reaches ~92%.
- **Backprop is far more efficient.** It reaches ~94.5% with about 230× less compute than the default GA. The GA can match it (95.0% at 1,000 generations), but needs about 750× the compute.
- **Crossover that respects neurons helps.** Swapping whole hidden units beats cutting the flat vector (+2.5 points), and both beat mutation alone (+11 points). Cutting at random separates neurons from their outgoing weights.
- **At a fixed budget, smaller populations evolved for longer did better.** The best was 50 × 600 generations.
- **The defaults are not optimal.** More mutation (0.2) and always applying crossover each helped on their own.

### What they don't show

- One-at-a-time studies miss interactions. The best single settings combined have not been tested together.
- Backprop was not tuned either. Its std of 2.2 points suggests early stopping sometimes ends training early. A higher learning rate or more patience would probably close the gap to the ~97% typically reported.
- These are 5 seeds on one small dataset with one fixed split. The differences of 1–2 points in the GA studies are within about one standard deviation.
- The timings were recorded while the full study ran with PyTorch using all CPU threads. Compare them with each other, not as absolute numbers.

## Project layout

```text
src/data.py            load, split (stratified), scale (train-only fit), digit-grid plot
src/model.py           MLP, vector <-> parameters, gene layout, batched population evaluation
src/ga.py              GAConfig (validated), tournament, crossover, mutation, σ schedule, run_ga
src/random_search.py   random-search baseline
src/backprop.py        Adam + early-stopping baseline
src/run_experiment.py  run one method/config, save results, CLI
src/study.py           comparison + one-variable studies (5 seeds each)
dashboard/app.py       Streamlit dashboard
tests/                 27 tests: data, vector round trip, batched forward, GA operators, elitism, saving, dashboard
results/runs/          single runs: <method>_<timestamp>_seed<k>/{config.json, history.csv, final.json}
results/studies/       study runs: <study>/<variant>_seed<k>/  (re-running a study overwrites)
```

The full development plan is in `../EvoMind_AI_Development_Plan.md`.
