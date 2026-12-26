# Methods

## Learning to predict instead of fitting

Let $p(f)$ be a prior over response functions of $k$ factors, scaled to $[-1, 1]$. For a data set $D = \lbrace (x_i, y_i)\rbrace _{i \le n}$ the ideal prediction is the posterior predictive distribution

$$p(y^\ast \mid x^\ast, D) = \int p(y^\ast \mid x^\ast, f)\thinspace  p(f \mid D)\thinspace  df .$$

A *prior-fitted network* (Müller et al. 2022) approximates it directly. Draw a function from the prior, draw $n$ runs and some new settings, and train a network $q_\theta(y^\ast \mid x^\ast, D)$ that receives all runs as input:

$$\min_\theta \ E_{f, D, x^\ast, y^\ast} \bigl[ -\log q_\theta(y^\ast \mid x^\ast, D) \bigr] .$$

The minimum over all functions $q$ is the exact posterior predictive distribution of the prior. After training, a new experiment needs one forward pass and no fitting. **The network is therefore Bayesian averaging over the prior, stored in weights. It cannot be better than the prior.**

## The prior

Given its hyperparameters every function is a Gaussian process with the kernel

$$K(x, z) = s^2\thinspace  k_{\text{smooth}}(x, z) + \sum_j a_j^2 x_j z_j + c^2 \sum_{i<j} a_i^2 a_j^2 x_i x_j z_i z_j + d^2 \sum_j a_j^4 x_j^2 z_j^2 .$$

- 45 % of the functions are only smooth, 25 % only quadratic, 30 % quadratic with a smooth deviation.
- $k_{\text{smooth}}$ is a squared exponential or a Matérn 5/2 kernel, each with probability one half, with a lognormal lengthscale for each factor (median 1.2, log sd 0.7). One in five is additive in the factors.
- **Sparsity**: a factor is inactive with a probability that itself is uniform between 0 and 0.6. The interaction of two factors has variance $c^2 a_i^2 a_j^2$, so strong interactions come with strong main effects.
- 30 % of the functions are bent by an exponential or a sigmoid curve afterwards.
- The noise has a standard deviation between 1 % and 120 % of that of the function, log-uniform.
- **Designs**: random settings, settings on the levels $-1, 0, 1$, two-level settings, and settings that crowd around one point, as in the later steps of an optimisation. 4 to 30 runs, 1 to 6 factors.

## The network

Every cell (run, factor) is a token, embedded from $(x, x^2, 1)$. The response is one more column. Its tokens hold $(y, 1, \log n, k)$ for finished runs and a learned vector for new settings. Each of the five layers has

1. attention between the cells of one run,
2. attention between the runs in one column, where only finished runs may be looked at,
3. a small network for each token.

So the prediction does not depend on the order of the runs or factors, new settings do not influence each other, and the same weights serve any number of factors. Attention over both directions of a table is the idea of TabPFN v2 (Hollmann et al. 2025). The width is 64 with four heads, 249 600 weights in total, stored in half precision.

The output for a new setting is a mixture of four normal distributions for the true response and another one for a new observation. The responses are standardised with the mean and standard deviation of the runs.

**Training**: 20 000 steps with 32 new data sets each, Adam, about 90 minutes on two processor cores. `training/train.py` repeats it.

## Comparison methods

- `gp_likelihood`: Matérn 5/2 with one lengthscale for each factor, all settings by maximum likelihood, five starts.
- `gp_penalised`: the same with mild lognormal priors on the settings, at the posterior mode. The median lengthscale grows with $\sqrt k$.
- `gp_average`: 2000 draws of the hyperparameters from the prior above, without the bending, weighted by their marginal likelihood. This is the target of the network, computed by brute force.
- `quadratic`: second-order polynomial, terms chosen forward by the corrected Akaike criterion.

## The next run

With $m^\ast$ the best predicted mean at a finished run, the expected improvement of a mixture is a weighted sum of the usual closed form,

$$\mathrm{EI}(x) = \sum_r w_r \bigl[ (\mu_r - m^\ast)\thinspace  \Phi(z_r) + \sigma_r\thinspace  \varphi(z_r) \bigr], \qquad z_r = (\mu_r - m^\ast)/\sigma_r ,$$

computed for the true response, not for a noisy observation. For a batch each chosen run enters the data with its predicted mean, and settings close to it count less (compare González et al. 2016).

`importance` is the total Sobol index of the predicted mean: the share of its variation that needs the factor, alone or in interactions (estimator of Jansen 1999).

## Test functions

Branin, six-hump camel, Ishigami, Hartmann with 3 and 6 factors, and the output transformerless circuit with 6 factors, all scaled to $[-1,1]^k$. The responses are divided by their standard deviation, and noise with a standard deviation of 0.1 is added. None of them was used in training or in the choice of the prior.

## Checks

- Mixtures: density, mean, variance, quantiles and expected improvement against numerical integration.
- The network: independent of the order of runs and factors, of the units of the response and of the other new settings; hidden runs have no influence.
- The likelihood of the fitted Gaussian process does not rise in any direction.
- The kernels of `gp_average` and of the training prior are equal, and their hyperparameters have the same means.
- The version in the browser gives the same numbers as the package.
