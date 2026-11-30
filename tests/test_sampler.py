"""Tests for bpprSampler: an updatable chain whose response can change."""
import numpy as np
import pytest

from pyBayesPPR import pyBayesPPR as pb


def make_data(seed=3, n=80):
    rng = np.random.RandomState(seed)
    X = rng.uniform(size=(n, 3))
    y = X[:, 0] + np.sin(4 * X[:, 1]) + rng.normal(scale=0.1, size=n)
    return X, y


def test_stepping_by_hand_reproduces_bppr():
    X, y = make_data()
    np.random.seed(5)
    m = pb.bppr(X, y, n_post=40, n_burn=0, silent=True)

    np.random.seed(5)
    s = pb.bppr_sampler(X, y)
    for _ in range(40):
        s.step(1)
        s.save()
    m2 = s.to_model()
    assert np.array_equal(m2.samples.n_ridge, m.samples.n_ridge)
    assert np.array_equal(m2.samples.coefs, m.samples.coefs)
    assert np.array_equal(m2.samples.s2, m.samples.s2)
    assert np.array_equal(m2.samples.var_coefs, m.samples.var_coefs)
    assert np.array_equal(m2.predict(X), m.predict(X))


def test_set_y_matches_a_rebuilt_state():
    X, y = make_data()
    np.random.seed(6)
    s = pb.bppr_sampler(X, y)
    s.step(100)
    assert s.state.n_ridge > 0
    y2 = y**2 - 3
    s.set_y(y2)

    s_new = pb.bppr_sampler(X, y2)
    s_new.state.load_draw(s_new.data, s_new.prior, s.state.snapshot())
    K = s.state.n_basis_total
    assert K == s_new.state.n_basis_total
    np.testing.assert_allclose(s.state.basis_mat, s_new.state.basis_mat)
    np.testing.assert_allclose(s.state.Bty[:K], s_new.state.Bty[:K], rtol=1e-12)
    np.testing.assert_allclose(s.state.qf_info.qf, s_new.state.qf_info.qf, rtol=1e-12)
    np.testing.assert_allclose(s.state.qf_info.ls_est, s_new.state.qf_info.ls_est, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(s.data.ssy, s_new.data.ssy)
    np.testing.assert_allclose(s.state.sse, s_new.state.sse, rtol=1e-10)
    assert s.state.log_mh_bd == s_new.state.log_mh_bd


def test_chain_follows_a_changing_response():
    X, y = make_data()
    np.random.seed(7)
    s = pb.bppr_sampler(X, y)
    s.step(200)
    s.set_y(y + 5)
    s.step(20)
    assert abs(np.mean(s.fitted()) - (np.mean(y) + 5)) < 0.05
    assert np.sqrt(np.mean((s.fitted() - y - 5)**2)) < 0.3


def test_s2_prior():
    X, y = make_data()
    np.random.seed(8)
    a = pb.bppr(X, y, n_post=30, n_burn=30, silent=True)
    np.random.seed(8)
    b = pb.bppr(X, y, n_post=30, n_burn=30, silent=True, s2_shape=0, s2_rate=0)
    assert np.array_equal(a.samples.s2, b.samples.s2)
    assert np.array_equal(a.samples.coefs, b.samples.coefs)

    np.random.seed(8)
    big = pb.bppr(X, y, n_post=100, n_burn=100, silent=True, s2_shape=1000, s2_rate=1000)
    assert np.mean(big.samples.s2) > 10 * np.mean(a.samples.s2)

    np.random.seed(9)
    fixed = pb.bppr(X, y, n_post=50, n_burn=50, silent=True, s2_fixed=0.02)
    assert np.all(fixed.samples.s2 == 0.02)
    assert np.sqrt(np.mean((fixed.predict(X).mean(0) - y)**2)) < 0.3


def test_no_intercept():
    X, y = make_data()
    yc = y - y.mean()
    np.random.seed(10)
    s = pb.bppr_sampler(X, yc, intercept=False)
    assert s.state.n_basis_total == 0
    assert np.array_equal(s.fitted(), np.zeros(len(y)))  # the empty model
    s.step(201)
    for _ in range(20):
        s.step(1)
        s.save()
        assert abs(np.mean(s.fitted())) < 1e-10
    assert s.state.n_ridge > 0
    m = s.to_model()
    P = m.predict(X)
    np.testing.assert_allclose(P[-1], s.fitted(), atol=1e-10)
    assert np.max(np.abs(P.mean(1))) < 1e-10
    assert np.sqrt(np.mean((P.mean(0) - yc)**2)) < 0.3

    np.random.seed(11)
    m2 = pb.bppr(X, yc, n_post=20, n_burn=50, silent=True, intercept=False)
    assert np.max(np.abs(m2.predict(X).mean(1))) < 1e-10
    m3 = pb.bppr_resume(m2, n_post=10, n_burn=5)
    assert np.max(np.abs(m3.predict(X).mean(1))) < 1e-10


def test_death_to_the_empty_model_without_intercept():
    X, y = make_data()
    np.random.seed(12)
    # A noisy response: on an exactly linear one the fit is near perfect, sse falls to the
    # rounding level of ssy and can go negative on some platforms (NaN s2, a frozen chain).
    s = pb.bppr_sampler(X, y - y.mean(), intercept=False, n_ridge_mean=0.5)
    s.step(50)
    assert s.state.n_ridge > 0
    s.set_y(np.random.normal(scale=0.01, size=len(y)))  # nothing left to explain
    s.step(300)
    assert s.state.n_ridge == 0
    assert s.state.n_basis_total == 0
    assert np.array_equal(s.fitted(), np.zeros(len(y)))


def test_resume_with_new_y():
    X, y = make_data()
    y2 = y + 3
    np.random.seed(13)
    m = pb.bppr(X, y, n_post=20, n_burn=100, silent=True, keep_sampler=True)
    assert isinstance(m.sampler, pb.bpprSampler)

    # live sampler: no rebuild, the adapted weights carry on
    r1 = pb.bppr_resume(m, y=y2, n_post=20, n_burn=20)
    assert r1.sampler is m.sampler
    assert r1.specs.n_keep == 20
    np.testing.assert_array_equal(r1.data.y, y2)
    assert abs(r1.predict(X).mean() - y2.mean()) < 0.05
    r1a = pb.bppr_resume(r1, y=y2, n_post=10, n_burn=0, append=True)
    assert r1a.specs.n_keep == 30
    assert r1a.samples.coefs.shape[0] == 30
    assert r1a.predict(X).shape == (30, len(y))

    # rebuild from the last draw
    m.sampler = None
    r2 = pb.bppr_resume(m, y=y2, n_post=20, n_burn=20)
    assert r2.sampler is None
    np.testing.assert_array_equal(r2.data.y, y2)
    assert abs(r2.predict(X).mean() - y2.mean()) < 0.05


def test_fit_keeps_adapted_weights():
    X, y = make_data()
    np.random.seed(14)
    m = pb.bppr(X, y, n_post=20, n_burn=100, silent=True)
    assert np.sum(m.w_feat) > X.shape[1]  # incremented by accepted births


def test_validation():
    X, y = make_data()
    with pytest.raises(AssertionError):
        pb.bppr_sampler(X, y, intercept=None)
    with pytest.raises(AssertionError):
        pb.bppr_sampler(X, y, s2_shape=-1)
    with pytest.raises(AssertionError):
        pb.bppr_sampler(X, y, s2_fixed=0)
    s = pb.bppr_sampler(X, y)
    with pytest.raises(AssertionError):
        s.set_y(y[:-1])


# --------------------------------------------------------------------------- #
# Local knot moves and add/drop-input moves
# --------------------------------------------------------------------------- #

def check_state_consistent(s):
    """The basis, its cross-products and the adaptive weights agree with the ridge functions"""
    st, data, prior = s.state, s.data, s.prior
    K = st.n_basis_total
    B = st.basis_mat
    np.testing.assert_allclose(st.BtB[:K, :K], B.T @ B, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(st.Bty[:K], B.T @ data.y, rtol=1e-8, atol=1e-8)
    for j in range(st.n_ridge):
        m = st.n_act[j]
        assert np.isclose(np.sum(st.proj_dir[j, :m]**2), 1)
        assert len(np.unique(st.feat[j, :m])) == m
        if st.ridge_type[j] == 'cont':
            proj = data.X_st[:, st.feat[j, :m]] @ st.proj_dir[j, :m]
            Bj, _ = prior.centre(pb.get_mns_basis(proj, st.knots[j]))
            np.testing.assert_allclose(B[:, st.basis_idx[j + 1]], Bj, rtol=1e-8, atol=1e-10)
    if s.specs.adapt_act_feat:
        counts = np.ones(prior.n_act_max)
        feat_counts = np.ones(data.p)
        for j in range(st.n_ridge):
            counts[st.n_act[j] - 1] += 1
            feat_counts[st.feat[j, :st.n_act[j]]] += 1
        np.testing.assert_array_equal(st.w_n_act, counts)
        np.testing.assert_array_equal(st.w_feat, feat_counts)


def test_default_moves_leave_the_sampler_unchanged():
    X, y = make_data()
    np.random.seed(7)
    a = pb.bppr_sampler(X, y).step(60)
    np.random.seed(7)
    b = pb.bppr_sampler(X, y, p_local=0.0, p_feat=0.0, local_width=0.2, feat_sd=0.3).step(60)
    assert np.array_equal(a.fitted(), b.fitted())
    assert a.accept_rate() == b.accept_rate()


def test_local_and_feat_moves_keep_the_state_consistent():
    X, y = make_data(n=120)
    np.random.seed(8)
    s = pb.bppr_sampler(X, y, n_act_max=3, p_local=0.5, p_feat=0.4)
    n_act_seen = set()
    for _ in range(300):
        s.step(1)
        n_act_seen.update(s.state.n_act[:s.state.n_ridge].tolist())
    check_state_consistent(s)
    assert {1, 2} <= n_act_seen
    assert 0 < s.accept_rate() < 1


def test_feat_moves_are_accepted_and_reversible():
    # With n_act_max = p every continuous ridge can gain and lose inputs; count accepted
    # add/drop moves directly.
    X, y = make_data(n=120)
    np.random.seed(9)
    s = pb.bppr_sampler(X, y, n_act_max=3)
    s.step(100)
    s.specs.p_feat = 1.0
    adds = drops = 0
    for _ in range(300):
        before = s.state.n_act[:s.state.n_ridge].sum()
        s.step(1)
        after = s.state.n_act[:s.state.n_ridge].sum()
        adds += after > before
        drops += after < before
    check_state_consistent(s)
    assert adds > 0 and drops > 0


def test_feat_moves_skip_non_continuous_inputs():
    X, y = make_data()
    X = np.column_stack([X, np.random.RandomState(1).randint(0, 2, size=len(y))])
    s = pb.bppr_sampler(X, y)
    prop = pb.bpprFeatProposal(s.state, s.data, s.prior, s.specs, True)
    assert not prop.valid


def test_local_change_keeps_the_direction():
    X, y = make_data()
    np.random.seed(10)
    s = pb.bppr_sampler(X, y).step(100)
    st = s.state
    for _ in range(20):
        prop = pb.bpprChangeProposal(st, s.data, s.prior, s.specs, local=True)
        if prop.ridge_basis is None:
            continue
        k = prop.idx_ridge
        np.testing.assert_array_equal(prop.proj_dir, st.proj_dir[k, :st.n_act[k]])
        proj = s.data.X_st[:, prop.feat] @ prop.proj_dir
        mk = np.quantile(proj, s.prior.p_dat_max)
        rg = (mk - proj.min()) / s.prior.prob_relu
        assert abs(prop.knots[0] - st.knots[k, 0]) <= s.specs.local_width * rg + 1e-12


def test_feat_and_local_settings_survive_resume():
    X, y = make_data()
    np.random.seed(11)
    m = pb.bppr(X, y, n_post=20, n_burn=20, silent=True, keep_sampler=True)
    m.sampler.specs.p_feat = 0.3
    m.sampler.specs.p_local = 0.2
    m.specs = m.sampler.specs
    m2 = pb.bppr_resume(m, n_post=20)
    assert m2.sampler.specs.p_feat == 0.3 and m2.sampler.specs.p_local == 0.2


def test_new_move_options_are_validated():
    X, y = make_data()
    with pytest.raises(AssertionError):
        pb.bppr_sampler(X, y, p_feat=1.5)
    with pytest.raises(AssertionError):
        pb.bppr_sampler(X, y, p_local=-0.1)
    with pytest.raises(AssertionError):
        pb.bppr_sampler(X, y, feat_sd=0)


# --------------------------------------------------------------------------- #
# Guard against non-positive sse on near-exact fits
# --------------------------------------------------------------------------- #

def test_get_sse_bound_replaces_cancellation():
    assert pb.get_sse(10.0, 0.9, 6.0) == 10.0 - 0.9 * 6.0
    ssy, c = 6.2, 1 - 1e-15
    qf = ssy * (1 + 4e-15)  # a few rounding errors above ssy
    assert ssy - c * qf < 0
    assert pb.get_sse(ssy, c, qf) == (1 - c) * ssy > 0


def test_log_ml_ratio_rejects_non_positive_sse():
    X, y = make_data()
    s = pb.bppr_sampler(X, y)
    assert s.prior.log_ml_ratio(0.0, 1.0, 80) == -np.inf
    assert s.prior.log_ml_ratio(-1e-15, 1.0, 80) == -np.inf
    assert s.prior.log_ml_ratio(2.0, 1.0, 80) == pytest.approx(-40 * np.log(2))
    s = pb.bppr_sampler(X, y, s2_shape=1.0, s2_rate=0.0)
    assert s.prior.log_ml_ratio(0.0, 1.0, 80) == -np.inf


def test_zero_sse_keeps_s2():
    X, y = make_data()
    s = pb.bppr_sampler(X, y, s2_init=0.37)
    s.state.sse = 0.0
    s.state.sampleSDResid(s.data, s.prior)
    assert s.s2() == 0.37


def test_exact_fit_stays_finite():
    # A noise-free response is fitted almost exactly; sse must stay positive and s2 finite
    # (formerly sse could go negative, s2 NaN and the chain freeze).
    X, y = make_data()
    np.random.seed(12)
    s = pb.bppr_sampler(X, X[:, 0] - X[:, 0].mean(), intercept=False, n_ridge_mean=0.5)
    for _ in range(200):
        s.step(1)
        assert s.state.sse > 0
        assert np.isfinite(s.s2()) and s.s2() > 0
