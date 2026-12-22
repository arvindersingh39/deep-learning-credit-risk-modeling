# Realistic sampling for neural credit-spread pricing

[![CI](https://github.com/arvindersingh39/deep-learning-credit-risk-modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/arvindersingh39/deep-learning-credit-risk-modeling/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-surrogate-EE4C2C)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A neural network that prices corporate credit spreads in the Merton (1976) jump-diffusion model, rebuilt from **Manzo and Qiao (2021), "Deep Learning Credit Risk Modeling"** (*The Journal of Fixed Income*) with one central change: **the network learns from realistic firms instead of uniformly random ones.**

On firms that look like real issuers, the change makes the network **3–4 times more accurate** with the same architecture, training budget and pricing model.

| On realistic firms | Paper's sampling | This project |
|---|---|---|
| Median relative error | 2.72% | **0.82%** |
| Spreads within 5% of exact | 69% | **95%** |

![Fitted against exact spreads, five maturities, both samplings](figures/04_errors/actual_vs_fitted_realistic.png)

---

## Background

**Credit spreads.** A company's bond pays more than a government bond because the company might default. That extra yield, the *credit spread*, is measured in basis points (1 bp = 0.01%). A healthy company might pay 50 bp; a distressed one 1,000 bp or more.

**Structural models.** In the Merton model, the company's assets move randomly over time and its debt is due at a fixed date. If the assets are worth less than the debt at that date, the company defaults. Bondholders therefore hold a safe bond *minus* a put option on the company's assets, and pricing that put gives the spread. Merton (1976) adds **jumps**, sudden drops in asset value, which is what lets even a safe company carry some short-term default risk.

**Why a neural network.** Five numbers describe a firm in this model: leverage $L$, asset volatility $\sigma_a$, jump frequency $\lambda$, average jump size $\mu_J$ and jump-size volatility $\sigma_J$. Turning them into spreads requires Fourier inversion, which is too slow when a model has to be fitted to market data, a task that needs millions of evaluations. Manzo and Qiao train a neural network once to imitate the pricer; afterwards it answers in under a microsecond.

**The catch.** A neural network is accurate where its training examples are dense. The paper draws its 50,000 training firms **uniformly** from a wide box: asset volatility anywhere from 0.1% to 200%, jumps that can wipe out 86% of a firm's assets. Most of those firms are deep in distress (the median trades at about 3,000 bp), so very little of the training effort goes to the firms that actually trade in the market.

---

## What this project does differently

| | Manzo and Qiao (2021) | This project |
|---|---|---|
| **Training firms** | Each parameter uniform and independent on a wide box | Drawn from **realistic distributions** built from stochastic-process models (a CIR law for asset variance, volatility-linked jump intensity, Beta leverage), with economic links between parameters |
| **Measure** | Not addressed | Parameters set on the pricing measure $Q$, with jump risk premia |
| **Pricing labels** | Fourier inversion (FFT), accuracy not reported | Fourier inversion with adaptive quadrature, **every label checked** against Merton's exact series (agreement better than 1 in 100,000) |
| **Network inputs and target** | Min-max scaled inputs, raw spreads | Log-scaled inputs with a fixed standardization, **log spreads** as target (errors measured in relative terms) |
| **Evaluation** | One $R^2$ per maturity | $R^2$, RMSE, MAE and relative error **by maturity, by type of firm and by spread level**, on realistic firms and on a uniform stress test |
| **Robustness** | One network | 2 samplings × 2 architectures × 3 random seeds |

Everything else is held fixed: the pricing model, the five maturities (1, 3, 5, 7, 10 years), 50,000 training firms, and the 2 × 100 network of the paper. Any difference in accuracy therefore comes from the sampling.

![Where each sampling puts its training firms, in network coordinates](figures/01_sampling/schemes_network_coords.png)

*Sampling 1 (grey) is the paper's uniform scheme; Sampling 2 (orange) is realistic. Dashed lines mark the parameter box.*

---

## Results

Test firms are never seen in training. *Realistic* firms come from the realistic distribution; the *uniform* stress test spreads firms over the whole parameter box. Uniform firms that lie further from realistic training data than real firms ever do are reported separately as *extrapolation*, so that a few extreme cases cannot dominate the averages.

**Relative error on spreads of at least 1 bp** (2 × 100 network, mean of three seeds):

| | Paper's sampling | Realistic sampling |
|---|---|---|
| Realistic firms: median error | 2.72% | **0.82%** |
| Realistic firms: 95th percentile | 18.2% | **4.9%** |
| Realistic firms: spreads within 5% of exact | 69% | **95%** |
| Realistic firms: $R^2$ on log spreads | 0.9964 | **0.9997** |
| Uniform stress test, in domain: median / 95th percentile | 3.5% / 28% | **2.4% / 13%** |
| Uniform stress test, extrapolation: median | **6%** | 50% |

- **Realistic sampling wins where it matters.** It is closer to the exact spread for 80% of realistic spreads, and better in every leverage, volatility and jump regime except leverage above 1, where the two are level. The gain is largest for safe firms (spreads below 100 bp), where uniform sampling has almost no data.
- **The trade-off is honest.** For the most distressed firms (spreads above 500 bp) and in the extreme corners of the parameter box, the paper's sampling is as good or better, because that is where it spent its budget.
- **$R^2$ hides the difference.** Both networks reach $R^2$ of 0.98–0.9995 on raw spreads; at the 1-year maturity the paper's sampling even has the *higher* $R^2$ while its 95th-percentile error is more than twice as large. A single $R^2$, the paper's headline metric, would not have revealed the gap.
- **Accuracy follows training density.** For both networks, error rises steadily with the distance between a test firm and its nearest training firms; realistic sampling wins by putting its data where real firms are.
- The network prices a firm in about 0.4 µs, around 100 times faster than the exact series.

### What each sampling teaches the network

![Distribution of spreads in each training set](figures/02_pricing/spread_distribution.png)

*Spreads of the 50,000 training firms at each maturity. The paper's sampling (grey) is almost entirely deep distress, around 3,000 bp or more; realistic sampling (orange) covers the 10–1,000 bp range where most CDS trade, with the upward-sloping term structure of healthy issuers. Dashed lines mark 100, 500 and 1,000 bp.*

### The whole error distribution

![Cumulative distribution of relative errors](figures/04_errors/error_ecdf.png)

*Share of spreads with relative error below a given level. On realistic firms 58% of the realistic-sampling network's spreads are within 1% of exact, against 22% for the paper's sampling; the dotted lines mark 1% and 10%. The right panel is the extrapolation zone, where the realistic network has almost no training data.*

### Accuracy by maturity

![Median and 95th-percentile relative error by maturity](figures/04_errors/error_by_maturity.png)

*The 1-year spread is the hardest for both networks; realistic sampling is ahead at every maturity on realistic firms and in domain. Whiskers span the three training seeds.*

### Accuracy by type of firm

![Relative error by regime, realistic test firms](figures/04_errors/regimes_realistic.png)

*Median (dot) to 95th percentile (line) of the relative error, by parameter regime and by 5-year spread level. The gap is widest for the safest firms.*

![Median error over leverage and asset volatility](figures/04_errors/heatmap_error.png)

*Median 5-year relative error across leverage and asset volatility on the uniform stress test. Realistic sampling is more accurate over most of the map; the bright column at leverage near 1.5 is the extrapolation zone.*

### Head to head

![Share of spreads where realistic sampling is closer to exact](figures/04_errors/head_to_head.png)

*Share of spreads where the realistic-sampling network is closer to the exact value, by 5-year spread level, with 95% bootstrap intervals. Above the dashed line, realistic sampling wins for most firms.*

### Why: accuracy follows training density

![Relative error against distance to the nearest training firms](figures/04_errors/error_vs_density.png)

*Relative error against the distance from a test firm to its 20th-nearest training firm. Error rises with distance for both networks. Realistic firms sit close to realistic training data and far from the paper's, which is why realistic sampling wins on them. The dashed line is the edge of the realistic training domain.*

---

## The notebooks

Each notebook opens with a short overview and a *paper vs. this project* table, and ends with its conclusions.

| Notebook | What it does |
|---|---|
| [`01_sampling.ipynb`](notebooks/01_sampling.ipynb) | Builds both training samplings and the two test sets; shows how realistic sampling links leverage, volatility and jumps, and where each sampling puts its firms |
| [`02_pricing.ipynb`](notebooks/02_pricing.ipynb) | Prices every firm at five maturities by Fourier inversion of the characteristic function; checks every spread against Merton's exact series |
| [`03_network.ipynb`](notebooks/03_network.ipynb) | Trains 12 networks (2 samplings × 2 architectures × 3 seeds) in PyTorch; learning curves, derivatives and speed |
| [`04_errors.ipynb`](notebooks/04_errors.ipynb) | Full error analysis: fitted vs. exact for every maturity, headline metrics, error by maturity and regime, head-to-head comparison, and why $R^2$ alone misleads |

The design report [`report/report.pdf`](report/report.pdf) gives the full mathematical specification: research questions, requirements, the paper's baseline and each modification (M1–M9) in detail.

---

## Repository layout

```
├── notebooks/          the four notebooks, run in order
├── src/crm/            shared code: plot theme, exact pricer, network and transforms
├── figures/            every figure, as PNG (PDFs are regenerated by the notebooks)
├── models/             the 12 trained networks (PyTorch state dicts)
├── report/             design report (LaTeX source and PDF)
├── tests/              pricer against Merton (1974) and Monte Carlo; networks on fresh firms
├── data/samples/       box.json: parameter box and settings; the generated data is not committed
└── pyproject.toml
```

## Reproducing the results

You need [uv](https://docs.astral.sh/uv/), which installs Python for you. The trained networks are included, so you can check the main result in seconds without retraining anything:

```bash
git clone https://github.com/arvindersingh39/deep-learning-credit-risk-modeling.git
cd deep-learning-credit-risk-modeling
uv sync
uv run pytest -q
```

The tests compare the exact pricer with Merton's (1974) formula and a Monte Carlo simulation. They then price 3,000 freshly drawn firms, outside every training and test set, and check that realistic sampling is at least twice as accurate as uniform sampling. (On those firms the median error is 0.7% against 2.6%.)

To rebuild everything from scratch, register the notebook kernel:

```bash
uv run python -m ipykernel install --sys-prefix --name crm --display-name "Python (credit_risk_model)"
```

Then run the notebooks in order with the *Python (credit_risk_model)* kernel. Notebook 01 regenerates all parameter sets (about 1 minute), notebook 02 prices them (about 7 minutes), notebook 03 trains the networks (about 5 minutes) and notebook 04 runs the analysis (about 1 minute). All random draws are seeded, so the results above are reproduced exactly.

## Scope and limitations

- **One model.** The study uses only Merton (1976), so that every network output can be checked against an exact formula. The paper also covers stochastic-volatility and reduced-form models.
- **Simulated firms.** Realistic distributions are built from plausible ranges for investment-grade and high-yield issuers; their hyperparameters are illustrative and would be fitted to published option-implied or CDS-implied estimates in a production setting.
- **No market calibration.** The paper calibrates to American Express CDS spreads. CDS data are proprietary, so this project stops at pricing accuracy; the report specifies a parameter-recovery experiment on simulated panels as the next step.
- **Leverage above 1.** Leverage is allowed up to 1.5 (debt above asset value), so that distressed firms are in scope. In the Merton model such firms default only at maturity, so their short-maturity spreads are very large.

## Reference

Manzo, G., and X. Qiao. 2021. "Deep Learning Credit Risk Modeling." *The Journal of Fixed Income*, Fall 2021, 101–127.

## License

[MIT](LICENSE) © 2026 Arvinder Singh
