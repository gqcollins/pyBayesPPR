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
    s = pb.bppr_sampler(X, X[:, 0] - X[:, 0].mean(), intercept=False, n_ridge_mean=0.5)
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
