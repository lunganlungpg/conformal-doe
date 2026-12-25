![conformal-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/conformal-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/conformal-doe/actions/workflows/tests.yml)

Intervals for blocked, split-plot, multi-site and spatial trials that do not need the normal distribution or approximate degrees of freedom. The package keeps two questions apart that are easily mixed up:

| Question | Tool | Assumption | Guarantee |
| --- | --- | --- | --- |
| What will the difference A − B be **at the next site**? | conformal prediction, `new_block` | sites are exchangeable | exact, any distribution |
| What is the **average effect** of A over B? | inverted sign-flip test, `effect_interval` | block differences are symmetric around the effect | exact, any such distribution |
| What will **one plot** at a new site yield? | conformal with equal weight per site, `new_plot` | sites and plots within sites are exchangeable | exact, any distribution |
| What would **this missing plot** have yielded? | spatially weighted conformal, `spatial_interval` | nearby plots behave alike | approximate, with a bound |

Conformal prediction does **not** give a confidence interval for a treatment effect. Its width does not shrink to zero with more data, because the next site stays uncertain.

**[Try it in the browser](https://lunganlungpg.github.io/conformal-doe/)** · [Maths](docs/methods.md)

![Width of the two intervals, coverage by number of sites, coverage across an uneven field](assets/coverage.svg)

## What came out

All results are simulations of 90 % intervals (95 % for effects), 4000 trials each unless stated.

- **Next site.** Conformal coverage was 89 to 91 % for all four site distributions and 10, 20 or 40 sites. Normal theory was not bad either: 88 to 94 %. The conformal interval was up to 40 % wider when a few sites are special, and 25 % shorter for skewed sites with 40 sites.
- **Average effect.** Both the sign-flip interval and the t interval kept their level. With 12 blocks and heavy tails the sign-flip interval was 2 to 7 % shorter. With 6 blocks it is 25 to 30 % wider, which is the price of exactness.
- **Plots are not sites.** Pooling 8 plots per site as if they were independent covers a new site in 77 % of cases with 3 sites, and 86 % with 10. The valid interval needs at least 19 sites to be finite.
- **Uneven noise.** If the right side of a field is noisier, an interval with equal weights covers 100 % on the left and 78 % on the right. Giving nearby plots more weight raises the right side to 95 %, with intervals that are 60 % wider there.

## Quick start

```bash
git clone https://github.com/lunganlungpg/conformal-doe
cd conformal-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import conformaldoe as C

rng = np.random.default_rng(1)
Y = rng.normal(size=(20, 3)) + [0.0, 1.0, 0.5]         # 20 sites, 3 varieties
D = C.block_contrast(Y, [-1, 1, 0])                    # variety 2 minus variety 1
print(C.new_block(D, alpha=0.1))                       # at the next site
print(C.effect_interval(D, alpha=0.1, rng=rng))        # on average

S = rng.normal(size=(12, 2, 3))                        # split plot: block, A, B
C.block_contrast(S, np.outer([0.5, 0.5], [1, -1, 0]))  # B1 - B2, averaged over A
```

## How many sites are enough?

| Confidence | Next site | Average effect | One plot at a new site |
| ---: | ---: | ---: | ---: |
| 80 % | 4 | 4 | 9 |
| 90 % | 9 | 5 | 19 |
| 95 % | 19 | 6 | 39 |

With fewer sites the functions return an infinite interval. This is not a defect: without further assumptions there is no valid finite answer.

```mermaid
flowchart TD
  Q{What do you want to know?} -->|a future site or plot| P[Conformal prediction]
  Q -->|the effect itself| E[Sign-flip interval]
  P --> S{Several plots per site?}
  S -->|no, one difference per site| N[new_block]
  S -->|yes| G[new_plot]
  P --> F{A plot in this field?}
  F -->|yes| W[spatial_interval]
```

## Limits

- Sites must be exchangeable: a trial network of good farms says nothing about poor farms.
- Coverage holds on average over trials, not separately for every kind of site.
- If the effect differs between sites in a skewed way, the sign-flip interval has no guarantee.

## References

- Barber, R. F., Candès, E. J., Ramdas, A. and Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *Annals of Statistics* 51, 816–845. [arXiv:2202.13415](https://arxiv.org/abs/2202.13415)
- Dunn, R., Wasserman, L. and Ramdas, A. (2023). Distribution-free prediction sets for two-layer hierarchical models. *JASA* 118, 2491–2502. [doi:10.1080/01621459.2022.2060112](https://doi.org/10.1080/01621459.2022.2060112)
- Hartigan, J. A. (1969). Using subsample values as typical values. *JASA* 64, 1303–1317.
- Lee, Y., Barber, R. F. and Willett, R. (2023). Distribution-free inference with hierarchical data. [arXiv:2306.06342](https://arxiv.org/abs/2306.06342)
- Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
