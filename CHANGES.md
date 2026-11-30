# pyBayesPPR (development version)
* `bppr_sampler()` gains optional local knot moves (`p_local`, `local_width`)
  and add/drop-input moves (`p_feat`, `feat_sd`; see `bpprFeatProposal`). Both
  are off by default, and the draws are then unchanged.
* `qf_info`: scale-invariant full-rank check (reciprocal condition number of
  the column-scaled Cholesky factor, max condition 1e6) in place of the ratio
  of Cholesky diagonal entries, which passed nearly collinear bases.
* `bppr_sampler()` / `bpprSampler`: an updatable chain (`step`, `set_y`,
  `save`, `to_model`). `bppr()` runs on it and gives identical draws.
* `bppr(keep_sampler=True)` and new `bppr_resume(model, y=None, ...)`.
* Fitted models keep the adapted proposal weights (`w_n_act`, `w_feat`).
* New options `intercept`, `s2_shape`, `s2_rate`, `s2_fixed`.

# pyBayesPPR 1.0.3
* bugfixes

# pyBayesPPR 1.0.2
* fix actions and upload to pypi

# pyBayesPPR 1.0.1
* rewrite to match R code for closely
* bugfixes
* deploy to PyPi


# pyBayesPPR 0.1
* initial version of package
