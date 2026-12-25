# Methods

## 1. The next block

Let $D_1, \dots, D_n$ be one contrast per block, for example yield of A minus yield of B at site $i$, and $D_{n+1}$ the same contrast at a new site.

**Assumption.** $D_1, \dots, D_{n+1}$ are exchangeable. Nothing is assumed about the plots inside a block. Correlated plots, unequal variances of A and B, or treatment-by-site interaction are all allowed.

For a candidate value $y$ let $m(y) = (\sum_i D_i + y)/(n+1)$ and compare the scores $R_i(y) = |D_i - m(y)|$ with $R_{n+1}(y) = |y - m(y)|$. The conformal set is

$$\mathcal C = \Big\lbrace y : \frac{1 + \#\lbrace i \le n : R_i(y) \ge R_{n+1}(y)\rbrace }{n+1} > \alpha\Big\rbrace .$$

At $y = D_{n+1}$ the scores are exchangeable, so the rank of the last one is uniform up to ties and $\Pr(D_{n+1} \in \mathcal C) \ge 1-\alpha$ for every $n$ and every distribution.

**Exact solution.** $R_i(y) = R_{n+1}(y)$ holds only if $D_i - m = y - m$ or $D_i - m = -(y - m)$, that is at

$$y = D_i \qquad\text{or}\qquad y = \frac{2S - (n+1)D_i}{n-1}, \quad S = \textstyle\sum_i D_i .$$

Between these $2n$ points the p-value is constant, so checking the points and the gaps between them gives the set without a grid. We report the smallest interval that contains it.

If $n < 1/\alpha - 1$ the p-value can never fall to $\alpha$ and the set is the whole line.

**Split plots.** Any contrast of the cells of a block gives one number per block. For a split-plot trial use the weights $a \otimes b$ with an average or a contrast for the whole-plot factor ($a$) and the sub-plot factor ($b$). The blocks stay the exchangeable units, so the two error strata need no separate treatment.

## 2. The effect

Assume $D_i = \tau + \varepsilon_i$ with independent $\varepsilon_i$ that are symmetric about 0. This holds if the effect is additive and the two plots of a block have exchangeable errors, because then $e_{ia} - e_{ib}$ and $e_{ib} - e_{ia}$ have the same distribution. Random allocation inside the blocks brings this about.

Under $H_0: \tau = \tau_0$ all $2^n$ sign patterns of $D_i - \tau_0$ are equally likely. For a non-empty subset $F$ let $\bar D_F$ be its mean. Flipping the signs in $F$ raises the sum exactly when $\bar D_F < \tau_0$. The one-sided p-value is therefore a count of subset means on one side of $\tau_0$, and inverting the test gives

$$\big[\bar D_{(k)},\ \bar D_{(2^n - k)}\big], \qquad \Pr(\tau \in \cdot) = 1 - \frac{2k}{2^n},$$

where $\bar D_{(1)} \le \dots \le \bar D_{(2^n-1)}$ are the ordered subset means (Hartigan's typical values) and $k = \lfloor \alpha 2^{n-1}\rfloor$. The smallest possible error rate is $2^{1-n}$, so at least $\log_2(2/\alpha)$ blocks are needed. For more than 14 blocks 9999 random subsets replace the full list. The level stays exact because the observed pattern is one of the random patterns under the hypothesis.

## 3. One plot at a new site

Site $k = 1, \dots, K$ has plots $Y_{k1}, \dots, Y_{kN_k}$. Sites are exchangeable, and so are the plots within each site, but plots of different sites are not exchangeable with plots of the same site. With weight $\tfrac{1}{K+1}$ for every site, shared equally by its plots, the upper bound is the $1-\alpha/2$ quantile of

$$\sum_{k=1}^{K}\sum_{i=1}^{N_k}\frac{1}{(K+1)N_k}\thinspace \delta_{Y_{ki}} + \frac{1}{K+1}\thinspace \delta_{+\infty},$$

and the lower bound is built in the same way. Together they cover a random plot of a new site with probability at least $1-\alpha$. The bound is finite only if $K \ge 2/\alpha - 1$. More plots per site do not change this.

`pooled_plots` gives every plot the same weight and ignores the sites. It is included to show the damage.

## 4. A plot in the same field

Half of the plots train a smoother (a Gaussian-process mean here, any predictor works). The other half gives absolute residuals $R_i$ at positions $s_i$. For a target at $s_0$ the residuals get weights $w_i = \exp(-|s_i - s_0|/h)$ and the target gets weight 1. The half-width is the weighted $1-\alpha$ quantile.

Plots of a field are not exchangeable, so there is no exact guarantee. For fixed weights and normalised $\tilde w_i$, Barber et al. show

$$\text{coverage} \ \ge\ 1 - \alpha - \sum_i \tilde w_i\thinspace  d_{\mathrm{TV}}\big(R(Z), R(Z^{i})\big),$$

where $Z^i$ is the data with plot $i$ and the target exchanged. Weights help when nearby plots are more alike than distant ones. A small $h$ leaves few effective plots and gives wide intervals.

## Simulations

| Example | Setting |
| --- | --- |
| Next site | $D_i = 1 + $ site effect with variance about 1: normal; $t_3$; centred lognormal; mixture with 12 % special sites |
| Effect | 6 or 12 blocks: normal; $t_2$; normal with a tenfold standard deviation in one block of ten |
| New plot | 8 plots per site, 75 % of the variance between sites |
| Uneven field | 10 × 20 plots, smooth trend, noise SD from 0.4 (left) to 2.0 (right), $h = 3$ plots, 6000 fields |

The standard error of a coverage from 4000 trials is about 0.5 percentage points.

## Checks

- The interval of section 1 agrees with a brute-force evaluation of the conformal p-value just inside and just outside its ends.
- The sign-flip interval agrees with the exact sign-flip test at its ends, and covers at its nominal level for Cauchy errors.
- Weighted and unweighted quantiles agree for equal weights.
