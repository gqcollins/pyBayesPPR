# pyBayesPPR
[![Build](https://github.com/gqcollins/pyBayesPPR/actions/workflows/Build.yml/badge.svg)](https://github.com/gqcollins/pyBayesPPR/actions/workflows/Build.yml)
[![PyPI version](https://badge.fury.io/py/pyBayesPPR.svg)](https://badge.fury.io/py/pyBayesPPR/)

![](logo.png)

A python implementation of Bayesian Projection Pursuit Regression (BayesPPR).

## Installation
Use for pypi
```bash
pip install pyBayesPPR
```

and for latest development version
```bash
pip install git+https://github.com/gqcollins/pyBayesPPR.git
```

## Updatable chains
`bppr_sampler()` sets up a BayesPPR chain that can be advanced a few iterations
at a time, with a response that may change between calls. This is for BayesPPR
as one block of a larger Gibbs sampler whose response is a latent variable:

```python
from pyBayesPPR import bppr_sampler
s = bppr_sampler(X, y)
s.step(500)                    # warm up
for it in range(n_outer):
    s.set_y(y_latent)          # O(nK); the basis is not rebuilt
    s.step(1)                  # one RJMCMC move + Gibbs draws
    f, s2 = s.fitted(), s.s2()
    s.save()
model = s.to_model()           # a bpprModel of the saved draws
```

`bppr(..., keep_sampler=True)` keeps the live chain in `model.sampler`, and
`bppr_resume(model, y=...)` continues it. Further options: `intercept=False`
(basis centred at the training means, so each draw averages zero over the
training inputs), `s2_shape`/`s2_rate` (inverse-gamma prior on the residual
variance) and `s2_fixed`.


************

Author: Gavin Collins
