![tabular-fm-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/tabular-fm-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/tabular-fm-doe/actions/workflows/tests.yml)

With fewer than 30 runs a Gaussian process must learn its lengthscales from almost nothing, and it is often sure of the wrong answer. This package contains a small transformer that was trained once on random response functions. It takes the runs of an experiment as input and returns predictive distributions in one pass, without fitting: the principle of TabPFN, at a size that runs in a browser. It is compared with strong Gaussian process baselines, including the one that it imitates.

**[Try it in the browser](https://lunganlungpg.github.io/tabular-fm-doe/)** · [Maths](docs/methods.md)

![Predictions from four runs, log density and coverage on six test functions](assets/surrogates.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/tabular-fm-doe
cd tabular-fm-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/, about 8 minutes
```

```python
import numpy as np
import priorfit as P

space = P.Space(temperature=(20, 60), ph=(5, 8))  # a dose: dose=(0.01, 10, "log")
runs = [(25, 5.5), (55, 5.5), (25, 7.5), (55, 7.5), (40, 6.5), (40, 6.5)]
X = space.code(runs)
y = np.array([61.0, 70.2, 64.5, 66.0, 78.1, 77.2])

truth, reading = P.network(X, y, space.code([(45, 6.2)]))
print(truth.mean, truth.quantile(0.05), truth.quantile(0.95))

new, gain = P.suggest(X, y, batch=2, rng=0)  # the next two runs
print(space.decode(new))
print(P.importance(X, y, rng=0))  # which factor matters more
print(P.leave_one_out(X, y))  # does it fit your data?
```

Every surrogate has the same interface, so `suggest(..., surrogate=P.gp_average)` works too.

## What came out

Six published test functions with 2 to 6 factors, none of them used in training, random designs with little noise, 20 repetitions each. *Log density* of new observations: higher is better, being sure and wrong is punished. *Coverage*: share of new observations inside the 90 % band.

| Surrogate | Log density, 6 runs | 10 runs | 20 runs | Coverage, 6 runs | 10 runs | 20 runs | Error of the mean, 10 runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Network** | −1.39 | −1.08 | −0.56 | 84 % | 87 % | 89 % | 0.75 |
| Averaged processes | −2.01 | −1.25 | −0.65 | 74 % | 84 % | 89 % | 0.75 |
| Process, mild priors | −3.15 | −2.02 | −0.98 | 64 % | 72 % | 80 % | 0.76 |
| Process, maximum likelihood | −8.34 | −5.07 | −1.88 | 53 % | 58 % | 71 % | 0.80 |
| Quadratic model | −2.77 | −3.20 | −1.37 | 78 % | 69 % | 80 % | 1.01 |

- **The uncertainty is nearly right, and that is the gain.** With 6 to 10 runs the 90 % band of a Gaussian process fitted by maximum likelihood contains only 53 to 58 % of new observations; that of the network 84 to 87 %.
- **The mean is not better.** The error of the predicted mean is about the same for the network and all Gaussian processes.
- **The network is Bayesian averaging in a fast form.** `gp_average` weights 2000 Gaussian processes from the same prior. It is about as good from 10 runs on, and slightly better in the mean from 15 runs on, but needs 0.5 to 0.9 seconds for each prediction instead of 0.04.
- **For step-by-step optimisation it is no improvement.** After 15 further runs the ordinary Gaussian process was closer to the optimum in three of four problems (Hartmann with 3 factors: median remaining gap 0.03 against 0.25 standard deviations of the response) and in the fourth about equal. The network does not resolve fine details near the optimum. Both were far better than random runs, except with six factors, where all methods were still far away. Averaged processes were too slow to include here.
- **Screening**: with 8 runs and 6 factors all three find the active factors about equally well (86, 85 and 80 % of the pairs in the right order; stepwise quadratic model 62 %).

```mermaid
flowchart LR
  P[Prior over response functions] --> T[Training, once]
  T --> N[Network]
  D[Your runs] --> N
  N --> M[Mixture for truth and for a reading]
  M --> S[Next runs]
  M --> I[Important factors]
  P --> A[Averaging over 2000 processes]
  D --> A
  A --> M
```

## Limits

- Trained for 1 to 6 factors and 4 to 30 runs, all factors numeric and scaled to $[-1, 1]$. Outside this range it warns.
- It knows only what its prior contains. A jump, a very sharp peak or strongly unequal noise is outside. Use `leave_one_out` on your data.
- This is not TabPFN. The original has far more parameters and a broader prior. An adapter with the same interface (`priorfit.tabpfn`) is included, but **it was not tested**, because the weights could not be downloaded where this was built.
- The outputs for the true response and for a reading are separate. At settings far from all runs they can disagree slightly.
- No blocks, no categorical factors, one response.

## Train it yourself

```bash
pip install -e ".[train]"
python training/train.py          # about 90 minutes on two processor cores
python training/export_page.py    # weights for the browser
```

Change `training/prior.py` to what you believe about your responses. That is the real design decision.

## References

- González, J., Dai, Z., Hennig, P. and Lawrence, N. (2016). Batch Bayesian optimization via local penalization. *Proceedings of AISTATS*, 648–657.
- Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637, 319–326.
- Jansen, M. J. W. (1999). Analysis of variance designs for model output. *Computer Physics Communications* 117, 35–43.
- Jones, D. R., Schonlau, M. and Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization* 13, 455–492.
- Müller, S., Hollmann, N., Pineda Arango, S., Grabocka, J. and Hutter, F. (2022). Transformers can do Bayesian inference. *International Conference on Learning Representations*.
- Müller, S., Feurer, M., Hollmann, N. and Hutter, F. (2023). PFNs4BO: in-context learning for Bayesian optimization. *Proceedings of ICML*, 25444–25470.
- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
