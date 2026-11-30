"""
Author: Gavin Collins
"""

import numpy as np
import scipy as sp
from scipy.special import comb, betaln
from scipy import stats
from itertools import combinations, chain
import time
import copy
from types import SimpleNamespace
from warnings import warn
import matplotlib.pyplot as plt
    
def get_move_type(n_ridge, n_quant, n_ridge_max):
    if n_ridge == 0:
      move_type = 'birth'
    elif n_ridge == n_ridge_max:
      if n_quant == 0:
        move_type = 'death'
      else:
        move_type = np.random.choice(['death', 'change'])
    else:
      if n_quant == 0:
        move_type = np.random.choice(['birth', 'death'])
      else:
        move_type = np.random.choice(['birth', 'death', 'change'])
    return move_type

def autocorrelation(chain, lag):
    """
    Calculate the autocorrelation of the chain at a specific lag.
    
    Parameters:
    - chain: 1D numpy array of numerical values.
    - lag: Integer specifying the lag at which to calculate autocorrelation.
    
    Returns:
    - autocorr: Autocorrelation value at the specified lag.
    """
    n = len(chain)
    mean = np.mean(chain)
    var = np.var(chain)
    
    # Ensure lag is non-negative and less than the length of the chain
    if lag < 0 or lag >= n:
        raise ValueError("Lag must be non-negative and less than the length of the chain.")
    
    # Calculate covariance
    cov = np.mean((chain[:n-lag] - mean) * (chain[lag:] - mean))
    
    # Normalize by variance, handling the case where variance is zero
    autocorr = cov / var if var > 0 else 0
    return autocorr

def effective_sample_size(chain):
    """
    Calculate the Effective Sample Size (ESS) for a given set of samples using numpy, with "chain" as the variable name.
    
    Parameters:
    - chain: Iterable of numerical values representing the samples.
    
    Returns:
    - ess: Effective Sample Size.
    """
    n = len(chain)
    if n < 2:
        return n
    
    # Check if variance is zero
    if np.var(chain) == 0:
        return 1  # Return ESS as 1 if there's no variability in the chain
    
    # Calculate autocorrelation for different lags
    max_lag = min(100, n // 2)  # Limiting the number of lags to check
    autocorrs = [autocorrelation(chain, lag) for lag in range(1, max_lag + 1)]
    
    # Sum the autocorrelations until they become non-positive
    sum_autocorrs = 0
    for autocorr in autocorrs:
        if autocorr <= 0:
            break
        sum_autocorrs += autocorr
    
    ess = n / (1 + 2 * sum_autocorrs)
    return ess

def split_chain_into_subchains(chain, n_subchains):
    """
    Split a single chain into multiple subchains.
    
    Parameters:
    - chain: A 1D numpy array or list representing the chain.
    - n_subchains: The number of subchains to split the chain into.
    
    Returns:
    - A 2D numpy array where each sub-array represents a subchain.
    """
    chain = np.array(chain)
    n_samples = len(chain)
    
    # Calculate the number of samples per subchain
    samples_per_subchain = n_samples // n_subchains
    
    # Trim the chain if necessary to make it evenly divisible
    trimmed_chain = chain[:samples_per_subchain * n_subchains]
    
    # Split the chain into subchains
    subchains = np.array_split(trimmed_chain, n_subchains)
    
    return np.array(subchains)

def calculate_rhat(chains):
    """
    Calculate the potential scale reduction factor, R-hat, for MCMC chains.
    
    Parameters:
    - chains: A 2D numpy array or list of lists where each sub-array/list represents a chain.
    
    Returns:
    - R-hat statistic for the chains.
    """
    chains = np.array(chains)  # Ensure chains is a numpy array for easier manipulation
    num_chains, num_samples = chains.shape
    if num_chains < 2 or num_samples < 2:
        return np.nan  # Not enough samples to split into informative subchains

    # Step 1: Calculate the within-chain variance
    W = np.mean(np.var(chains, axis=1, ddof=1))
    if not W > 0:
        return np.nan  # No within-chain variability, so R-hat is undefined

    # Step 2: Calculate the between-chain variance
    chain_means = np.mean(chains, axis=1)
    B = np.var(chain_means, ddof=1) * num_samples
    
    # Step 3: Estimate the marginal posterior variance
    V_hat = ((num_samples - 1) / num_samples) * W + (1 / num_samples) * B
    
    # Step 4: Calculate R-hat
    R_hat = np.sqrt(V_hat / W)
    
    return R_hat

def lchoose(n, k):
    return -betaln(1 + n - k, 1 + k) - np.log(n + 1)
        
def combn(n, k):
    """Get all combinations of indices from 0:n of length k"""
    # https://stackoverflow.com/questions/16003217/n-d-version-of-itertools-combinations-in-numpy
    count = comb(n, k, exact=True)
    idx = np.fromiter(chain.from_iterable(combinations(range(n), k)), int, count=count * k)
    return idx.reshape(-1, k)

def dwallenius(w_feat_norm, feat):
    """Multivariate Walenius' noncentral hypergeometric density function with some variables fixed"""
    if(len(feat) == len(w_feat_norm)):
        return 1.0
    else:
        logMH = w_feat_norm[feat] / (1 - np.sum(w_feat_norm[feat]))
        j = len(logMH)
        ss = 1 + (-1)**j / (np.sum(logMH) + 1)
        for i in range(1, j):
            idx = combn(j, i)
            ss += (-1)**i * np.sum(1 / (np.sum(logMH[idx], axis=1) + 1))
        return ss

def get_cat_basis(Xj):
    p = np.shape(Xj)[1]
    if p > 1:
        basis = 1 - np.prod(1 - Xj, axis=1, keepdims=True)
    else:
        basis = Xj.copy()
    return basis

def rps(mu, kappa): # Get a random draw from the "power spherical" distribution, which has density f(x) \propto (1 + t(mu) %*% x)^kappa
    d = len(mu)
    
    uhat = -mu
    uhat[0] = uhat[0] + 1
    u = uhat / np.sqrt(np.sum(uhat**2))
    
    b = (d - 1)/2
    a = b + kappa
    z = np.random.beta(a, b)
    t = 2*z - 1
    
    temp = np.random.normal(size = d - 1)
    v = temp / np.sqrt(np.sum(temp**2))
    y = np.append([t], np.sqrt(1 - t**2) * v)
    
    uy = np.sum(u * y)
    x = y - 2 * u * uy
    return x

def relu(x): # Get relu of input
    return np.reshape((np.abs(x) + x) / 2, (len(x), 1))

def get_mns_basis(u, knots): # Get modified natural spline basis
    n_knots = len(knots)
    df = n_knots - 2
    
    basis = relu(u - knots[0]) # Initialize basis -- would be basis = u for ns
    
    if df > 1:
      n_internal_knots = n_knots - 3
      r = []
      d = []
      for k in range(1,n_knots):
          r.append(relu(u - knots[k])**3)
      for k in range(df):
          d.append((r[k] - r[df]) / (knots[df + 1] - knots[k + 1]))
      for k in range(n_internal_knots):
          basis = np.hstack([basis, d[k] - d[n_internal_knots]])
    return basis

def get_log_mh_bd(n_ridge_prop, n_quant_prop, n_ridge_max):
    if n_ridge_prop == 0:
        alpha0 = 0
    elif n_ridge_prop == n_ridge_max:
        if n_quant_prop == 0:
            alpha0 = 0
        else:
            alpha0 = np.log(2)
    else:
        if n_quant_prop == 0:
            alpha0 = np.log(2)
        else:
            alpha0 = np.log(3)

    return alpha0

def get_sse(ssy, c_var_coefs, qf):
    """Residual sum of squares under the Zellner-Siow prior, ssy - c qf. Because qf <= ssy (a
    projection) and 0 <= c <= 1, sse = (1 - c) ssy + c (ssy - qf) >= (1 - c) ssy. The subtraction
    loses all its digits when the fit is nearly exact and c is nearly 1, and can then come out
    negative (NaN s2, a frozen chain); the bound, computed without cancellation, is used instead.
    In exact arithmetic the bound never binds, so draws are otherwise unchanged."""
    return max(ssy - c_var_coefs * qf, (1 - c_var_coefs) * ssy)


class qf_info:
    def __init__(self, BtB, Bty, intercept=True):
        """Get the quadratic form y'B solve(B'B) B'y, as well as least squares coefs and cholesky of B'B.
        qf is None if B'B is singular or badly conditioned. An empty basis is the zero model.

        A basis is rejected when its columns are nearly collinear: when the condition number of B
        with unit columns, estimated by 1 / rcond of R diag(1 / sqrt(diag(B'B))), exceeds maxcond.
        The test is scale-invariant, so columns of very different size (the intercept against a
        ReLU ridge) are not mistaken for collinear ones, and a nearly collinear set cannot pass on
        its pivots alone, as it could under the old ratio of Cholesky diagonal entries. Beyond
        maxcond = 1e6 (1e12 for B'B) the normal equations lose most of their digits, and qf can
        exceed y'y. intercept is kept for the callers' signature; the scaling makes the intercept
        need no special treatment."""
        maxcond = 1e6
        self.dim = None
        self.chol = None
        self.ls_est = None
        self.qf = None

        if len(Bty) == 0:
            self.dim = 0
            self.chol = np.zeros((0, 0))
            self.ls_est = np.zeros(0)
            self.qf = 0.0
            return

        try:
            chol_BtB = sp.linalg.cholesky(BtB, lower=False)  # might be a better way to do this with sp.linalg.cho_factor
        except (np.linalg.LinAlgError, ValueError):
            return
        d = np.diag(chol_BtB)
        dim = len(d)
        if not np.all(np.isfinite(chol_BtB)) or np.any(d <= 0):
            return
        if dim > 1:
            scaled = chol_BtB / np.sqrt(np.diag(BtB))[None, :]
            rc, info = sp.linalg.lapack.dtrcon(scaled, norm='1', uplo='U', diag='N')
            if info != 0 or not rc > 1 / maxcond:
                return
        
        self.dim = dim
        self.chol = chol_BtB
        self.ls_est = sp.linalg.solve_triangular(self.chol, sp.linalg.solve_triangular(self.chol, Bty, trans=1))
        self.qf = Bty.T @ self.ls_est
        return
    
    def get_inv_chol(self):
        if self.dim == 0:
            self.inv_chol = np.zeros((0, 0))
        else:
            self.inv_chol = sp.linalg.solve_triangular(self.chol, np.identity(self.dim))
        return

    def update_y(self, Bty):
        """Recompute the least squares coefs and quadratic form for a new B'y, reusing the Cholesky
        factor (and its inverse), which depend only on the basis"""
        if self.dim == 0:
            self.ls_est = np.zeros(0)
            self.qf = 0.0
            return
        self.ls_est = sp.linalg.solve_triangular(self.chol, sp.linalg.solve_triangular(self.chol, Bty, trans=1))
        self.qf = Bty.T @ self.ls_est
        return
        
    
class bpprPrior:
    def __init__(self, n_ridge_mean, n_ridge_max, n_act_max, df_spline,
                 prob_relu, prior_coefs, shape_var_coefs, scale_var_coefs,
                 n_dat_min, intercept=True, s2_shape=0.0, s2_rate=0.0, s2_fixed=None
                 ):
        assert prior_coefs in ['zs', 'flat'], "prior_coefs must be either 'zs' or 'flat'"
        assert intercept in (True, False), "intercept must be True or False"
        assert s2_shape >= 0 and s2_rate >= 0, "s2_shape and s2_rate must be non-negative"
        assert s2_fixed is None or s2_fixed > 0, "s2_fixed must be None or positive"
        self.intercept = bool(intercept)
        self.s2_shape = s2_shape
        self.s2_rate = s2_rate
        self.s2_fixed = s2_fixed
        self.jeffreys = (s2_shape == 0 and s2_rate == 0)  # the improper 1/s2 prior
        self.n_ridge_mean = n_ridge_mean
        self.n_ridge_max = n_ridge_max
        self.n_act_max = n_act_max
        self.df_spline = df_spline
        self.knot_quants = np.linspace(0.0, 1.0, num=self.df_spline + 1)
        self.prob_relu = prob_relu
        self.prior_coefs = prior_coefs
        self.shape_var_coefs = shape_var_coefs
        self.scale_var_coefs = scale_var_coefs
        self.n_dat_min = n_dat_min
        return
    
    def calibrate(self, data): # Maximum proportion of inactive datapoints in a ridge function
        if self.prior_coefs == 'zs':
            if self.shape_var_coefs is None:
                self.shape_var_coefs = 0.5
            if self.scale_var_coefs is None:
                self.scale_var_coefs = data.n/2
                
        if self.n_dat_min is None:
            self.n_dat_min = min(20, 0.1 * data.n)
        if self.n_dat_min <= self.df_spline:
            warn('n_dat_min too small. If n_dat_min was set by default, df_spline is large compared to the sample size. Setting n_dat_min = df_spline + 1')
            self.n_dat_min = self.df_spline + 1
        self.p_dat_max = 1.0 - self.n_dat_min / data.n 
        
        n_cat = int(np.sum(data.feat_type == 'cat'))
        n_usable = int(np.sum(data.feat_type != ''))  # constant features are never active
        if self.n_act_max is None:
            self.n_act_max = int(min(3, n_usable - n_cat) + min(3, np.ceil(n_cat/2)))
        # Cannot activate more features than are available to propose
        self.n_act_max = min(self.n_act_max, n_usable)
        assert self.n_act_max > 0, 'n_act_max <= 0. All features may be constant.'

        self.proj_dir_mn = [np.repeat(1/np.sqrt(a), a) for a in range(1, self.n_act_max+1)] # prior mean for proj_dir (arbitrary, since prior precision is zero)
        
        if self.n_ridge_max is None:
            self.n_ridge_max = int(min(150, np.floor(data.n/self.df_spline) - 2))
        assert self.n_ridge_max > 0, 'n_ridge_max <= 0. If n_ridge_max was set by default, df_spline is too large compared to the sample size.'
        return

    def log_ml_ratio(self, sse_prop, sse, n):
        """Log ratio of marginal likelihoods (coefficients and, unless fixed, the residual variance
        integrated out) between residual sums of squares sse_prop and sse. -inf (reject) when an
        argument of the logs is not positive (sse = 0, which only rounding can give), rather than an
        infinite or NaN ratio."""
        if self.s2_fixed is not None:
            return -(sse_prop - sse) / (2 * self.s2_fixed)
        if self.jeffreys:
            if not (sse_prop > 0 and sse > 0):
                return -np.inf
            return -n/2 * (np.log(sse_prop) - np.log(sse))
        if not (self.s2_rate + sse_prop/2 > 0 and self.s2_rate + sse/2 > 0):
            return -np.inf
        return -(n/2 + self.s2_shape) * (np.log(self.s2_rate + sse_prop/2) - np.log(self.s2_rate + sse/2))

    def centre(self, B):
        """Without an intercept each ridge's basis is centred at its training means"""
        if self.intercept:
            return B, None
        mn = np.mean(B, axis=0)
        return B - mn, mn
        
    
class bpprData:
    def __init__(self, X, y):
        self.X = np.asarray(X, dtype=float).copy()
        self.y = np.asarray(y, dtype=float).copy()
        return

    def set_y(self, y):
        y = np.asarray(y, dtype=float).copy()
        assert y.shape == (self.n,), 'y must have length equal to the number of rows of X'
        assert not np.any(np.isnan(y)), 'y must not contain missing values'
        self.y = y
        self.ssy = self.y.T @ self.y
        return

    def summarize(self, prior):
        self.n, self.p = np.shape(self.X)
        self.ssy = self.y.T @ self.y
        self.mn_X = np.zeros(self.p)
        self.sd_X = np.ones(self.p)
        self.feat_type = []
        for j in range(self.p):
            n_unique = len(set(self.X[:, j]))
            if n_unique == 1:
                self.feat_type.append('')
            elif n_unique == 2:
                self.feat_type.append('cat')
            else:
                self.mn_X[j] = np.mean(self.X[:, j])
                self.sd_X[j] = np.std(self.X[:, j], ddof=1)
                if n_unique <= prior.df_spline:
                    self.feat_type.append('disc')
                else:
                    self.feat_type.append('cont')
        self.feat_type = np.array(self.feat_type)
        self.standardize()
        return
        
    def standardize(self, X=None):
        # Cast to float so that integer inputs are not truncated on assignment
        if X is None: # get standardized version of self.X
            self.X_st = np.asarray(self.X, dtype=float).copy()
            for j in range(self.p):
                self.X_st[:, j] = (self.X[:, j] - self.mn_X[j]) / self.sd_X[j]
            return
        else: # return standardized version of X
            X_st = np.asarray(X, dtype=float).copy()
            for j in range(self.p):
                X_st[:, j] = (X[:, j] - self.mn_X[j]) / self.sd_X[j]
            return X_st
            

class bpprSpecs:
    # Optional extra moves (bpprState.update); the defaults leave the sampler unchanged
    p_local = 0.0      # probability that a change move is local (bpprChangeProposal)
    local_width = 0.05 # half-width of a local knot move, as a fraction of the knot's prior range
    p_feat = 0.0       # probability of an add/drop-input move (bpprFeatProposal)
    feat_sd = 0.1      # sd of the new input's direction component in an add

    def __init__(self, n_post, n_burn, n_adapt, n_thin,
                 w_n_act, w_feat, adapt_act_feat, scale_proj_dir_prop
                 ):
        assert n_thin <= n_post, 'n_thin > n_post. No posterior samples will be obtained.'
        self.n_post = n_post
        self.n_burn = n_burn
        self.n_adapt = n_adapt
        self.n_thin = n_thin
        self.n_post -= self.n_post % self.n_thin
        self.n_keep = int(np.floor(self.n_post/self.n_thin))
        self.n_pre = self.n_adapt + self.n_burn
        self.n_draws = self.n_pre + self.n_post
        
        if w_n_act is None:
            self.w_n_act = None # assign later
        else:
            self.w_n_act = w_n_act.copy()
        if w_feat is None:
            self.w_feat = None # assign later
        else:
            self.w_feat = w_feat.copy()
        self.adapt_act_feat = adapt_act_feat
        
        if scale_proj_dir_prop is None:
            self.proj_dir_prop_prec = 1000.0  # scale_proj_dir_prop = 0.002
        else:
            assert scale_proj_dir_prop > 0 and scale_proj_dir_prop <= 1, "scale_proj_dir_prop must be in (0, 1]"
            inv_scale_proj_dir_prop = 1/scale_proj_dir_prop
            self.proj_dir_prop_prec = (inv_scale_proj_dir_prop - 1) + np.sqrt(inv_scale_proj_dir_prop * (inv_scale_proj_dir_prop - 1))
        return
    
    def calibrate(self, data, prior):
        if prior.prior_coefs == 'flat':
            self.n_adapt = self.n_pre
            self.n_burn = 0

        if self.w_n_act is None:
            self.w_n_act = np.ones(prior.n_act_max)

        if self.w_feat is None:
            self.w_feat = np.ones(data.p)
        else:
            self.w_feat = np.asarray(self.w_feat, dtype=float)

        # Constant features carry no information, so give them zero weight
        self.w_feat[data.feat_type == ''] = 0.0
        assert np.sum(self.w_feat) > 0, 'No features have positive weight. All features may be constant.'
        return
    
    
class bpprBirthProposal:
    def __init__(self, state, data, prior, specs):
        self.n_ridge = state.n_ridge + 1
        # Propose number of active features
        self.n_act = np.random.choice(prior.n_act_max, p=state.w_n_act_norm) + 1
        if specs.adapt_act_feat:
            # Nott, Kuk, Duc for n_act
            state.log_mh_act_feat = -(np.log(prior.n_act_max) + np.log(state.w_n_act_norm[self.n_act-1]))
            # Propose features to include
            if self.n_act == 1:
                self.feat = np.random.choice(data.p, 1)
            else:
                self.feat = np.random.choice(data.p, self.n_act, p=state.w_feat_norm, replace=False)
            if self.n_act > 1  and  self.n_act < prior.n_act_max:
                state.log_mh_act_feat -= lchoose(data.p, self.n_act) + np.log(dwallenius(state.w_feat_norm, self.feat))  # Nott, Kuk, Duc for feat
        else:
            # Propose features to include
            self.feat = np.random.choice(data.p, self.n_act, p=state.w_feat_norm, replace = False)

        if np.all(data.feat_type[self.feat] == 'cat'):  # Are all of the proposed features categorical?
            self.ridge_type = 'cat'
            self.n_quant = state.n_quant
            self.proj_dir = [np.nan]
            self.knots = [np.nan]
            self.ridge_basis = get_cat_basis(data.X_st[:, self.feat])
            self.n_basis = 1
        else:
            self.n_quant = state.n_quant + 1
            if self.n_act == 1:
                self.proj_dir = np.random.choice([-1, 1], 1)
            else:
                # Propose direction
                self.proj_dir = rps(prior.proj_dir_mn[self.n_act - 1], 0.0)
            self.proj = data.X_st[:, self.feat] @ self.proj_dir # Get proposed projection
            
            if np.any(data.feat_type[self.feat] == 'cont'):  # Are any proposed features continuous?
                self.ridge_type = 'cont'
                max_knot0 = np.quantile(self.proj, prior.p_dat_max)
                rg_knot0 = (max_knot0 - np.min(self.proj)) / prior.prob_relu
                knot0 = max_knot0 - rg_knot0 * np.random.uniform()
                self.knots = np.append([knot0], np.quantile(self.proj[self.proj > knot0], prior.knot_quants))  # Get proposed knots
                if len(np.unique(self.knots)) < len(self.knots): # duplicates
                    self.ridge_basis = None
                    return
                # Get proposed basis functions
                self.ridge_basis = get_mns_basis(self.proj, self.knots)
                self.n_basis = prior.df_spline
                # The proposed features are a mix of categorical and discrete quantitative
            else:
                self.ridge_type = 'disc'
                self.knots = [np.nan]
                self.ridge_basis = self.proj[:, None].copy()
                self.n_basis = 1
        self.ridge_basis, self.basis_mn = prior.centre(self.ridge_basis)

        # inner product of proposed new basis functions
        self.PtP = self.ridge_basis.T @ self.ridge_basis
        self.BtP = state.basis_mat.T @ self.ridge_basis
        self.Pty = self.ridge_basis.T @ data.y
        
        self.idx_ridge = state.n_ridge
        basis_idx_start = state.basis_idx[self.idx_ridge].stop
        self.basis_idx = slice(basis_idx_start, basis_idx_start + self.n_basis)
        return
    
    def get_log_mh(self, state, data, prior):
        self.qf_info = qf_info(state.BtB[:(state.n_basis_total + self.n_basis), :(state.n_basis_total + self.n_basis)],
                               state.Bty[:(state.n_basis_total + self.n_basis)], prior.intercept)

        self.log_mh = None
        if self.qf_info.qf is not None:
            if self.qf_info.qf < data.ssy:
                self.log_mh_bd = get_log_mh_bd(self.n_ridge, self.n_quant, prior.n_ridge_max)

                self.sse = get_sse(data.ssy, state.c_var_coefs, self.qf_info.qf)

                # Compute the acceptance probability
                self.log_mh = (
                    state.log_mh_bd - self.log_mh_bd + state.log_mh_act_feat + # Adjustment for probability of birth proposal
                    prior.log_ml_ratio(self.sse, state.sse, data.n) + # Part of the marginal likelihood
                    np.log(prior.n_ridge_mean/(state.n_ridge + 1)) # Prior and proposal distribution
                    )
                if prior.prior_coefs == 'zs':
                    # The rest of the marginal likelihood for Zellner-Siow prior
                    self.log_mh -= self.n_basis * np.log(state.var_coefs + 1)/2
                else:
                    # The rest of the marginal likelihood for flat prior
                    self.log_mh += np.log(10e-6)
        return
    
    
class bpprDeathProposal:
    def __init__(self, state, data, prior, specs):
        # Choose random index to delete
        self.idx_ridge = np.random.choice(state.n_ridge)

        self.n_act = state.n_act[self.idx_ridge]
        self.feat = state.feat[self.idx_ridge, :self.n_act]
        if specs.adapt_act_feat:
            state.log_mh_act_feat = np.log(prior.n_act_max) + np.log((state.w_n_act[self.n_act-1] - 1)/(np.sum(state.w_n_act) - 1))
            self.w_feat = state.w_feat.copy()
            self.w_feat[self.feat] -= 1
            self.w_feat_norm = self.w_feat/np.sum(self.w_feat)
            if self.n_act > 1:
                state.log_mh_act_feat += lchoose(data.p, self.n_act) + np.log(dwallenius(self.w_feat_norm, self.feat))  # Nott, Kuk, and Duc

        self.idx_basis = list(range(state.n_basis_total))
        del self.idx_basis[state.basis_idx[self.idx_ridge + 1]]     
        
        self.n_ridge = state.n_ridge - 1
        if state.ridge_type[self.idx_ridge] == 'cat':
            self.n_quant = state.n_quant
        else:
            self.n_quant = state.n_quant - 1
        return
    
    def get_log_mh(self, state, data, prior):
        self.qf_info = qf_info(state.BtB[np.ix_(self.idx_basis, self.idx_basis)],
                               state.Bty[self.idx_basis], prior.intercept)
        
        self.log_mh = None
        if self.qf_info.qf is not None:
            if self.qf_info.qf < data.ssy:
                self.log_mh_bd = get_log_mh_bd(self.n_ridge, self.n_quant, prior.n_ridge_max)

                self.sse = get_sse(data.ssy, state.c_var_coefs, self.qf_info.qf)
                self.n_basis = state.n_basis_ridge[self.idx_ridge + 1]

                # Compute acceptance probability
                self.log_mh = (state.log_mh_bd - self.log_mh_bd + state.log_mh_act_feat + # Adjustment for probability of death proposal
                               prior.log_ml_ratio(self.sse, state.sse, data.n) + # Part of the marginal likelihood
                               np.log(state.n_ridge/prior.n_ridge_mean) # Prior and proposal distribution
                               )
                
                if prior.prior_coefs == 'zs':
                    # The rest of the marginal likelihood for Zellner-Siow prior
                    self.log_mh += 0.5 * self.n_basis * np.log(state.var_coefs + 1)
                else:
                    # The rest of the marginal likelihood for flat prior
                    self.log_mh -= np.log(10e-6)
        return
    
    
class bpprChangeProposal:
    def __init__(self, state, data, prior, specs, local=False):
        """local=True: keep the direction and move the first knot by a uniform step of at most
        specs.local_width times the width of its prior range, rejecting steps that leave the range.
        The step is symmetric and the knot's prior is uniform on that range, so the acceptance
        ratio is the likelihood ratio, as for the ordinary change move."""
        self.idx_ridge = np.random.choice(state.idx_ridge_quant) # Which ridge function should we change?

        self.n_act = state.n_act[self.idx_ridge].copy()
        self.feat = state.feat[self.idx_ridge][:self.n_act].copy()
        proj_dir_curr = state.proj_dir[self.idx_ridge][:self.n_act].copy()

        # Get proposed direction
        if local:
            if state.ridge_type[self.idx_ridge] != 'cont':
                self.ridge_basis = None  # nothing to move
                return
            self.proj_dir = proj_dir_curr
        elif state.n_act[self.idx_ridge] == 1:
            self.proj_dir = np.random.choice([-1, 1], 1)
        else:
            self.proj_dir = rps(proj_dir_curr, specs.proj_dir_prop_prec)

        self.proj = data.X_st[:,self.feat] @ self.proj_dir # Get proposed projection

        if state.ridge_type[self.idx_ridge] == 'cont':  # Are any variables continuous for this ridge function?
            max_knot0 = np.quantile(self.proj, prior.p_dat_max)
            rg_knot0 = (max_knot0 - np.min(self.proj)) / prior.prob_relu
            if local:
                knot0 = state.knots[self.idx_ridge, 0] + specs.local_width * rg_knot0 * (2 * np.random.uniform() - 1)
                if knot0 > max_knot0 or knot0 < max_knot0 - rg_knot0:
                    self.ridge_basis = None
                    return
            else:
                knot0 = max_knot0 - rg_knot0 * np.random.uniform()
            self.knots = np.append([knot0], np.quantile(self.proj[self.proj > knot0], prior.knot_quants))  # Get proposed knots
            if len(np.unique(self.knots)) < len(self.knots): # duplicates
                self.ridge_basis = None
                return
            self.ridge_basis = get_mns_basis(self.proj, self.knots) # Get proposed basis function
        else:
            self.knots = [np.nan]
            self.ridge_basis = self.proj[:, None].copy()
        self.ridge_basis, self.basis_mn = prior.centre(self.ridge_basis)

        # inner product of proposed new basis functions
        PtP = self.ridge_basis.T @ self.ridge_basis
        BtP = state.basis_mat.T @ self.ridge_basis
        Pty = self.ridge_basis.T @ data.y

        self.BtB = state.BtB[:state.n_basis_total, :state.n_basis_total].copy()
        self.BtB[state.basis_idx[self.idx_ridge + 1], :] = BtP.T.copy()
        self.BtB[:, state.basis_idx[self.idx_ridge + 1]] = BtP.copy()
        self.BtB[state.basis_idx[self.idx_ridge + 1], state.basis_idx[self.idx_ridge + 1]] = PtP.copy()

        self.Bty = state.Bty[:state.n_basis_total].copy()
        self.Bty[state.basis_idx[self.idx_ridge + 1]] = Pty.copy()
        return
    
    def get_log_mh(self, state, data, prior):
        self.qf_info = qf_info(self.BtB, self.Bty, prior.intercept)
        
        self.log_mh = None
        if self.qf_info.qf is not None:
            if self.qf_info.qf < data.ssy:
                self.sse = get_sse(data.ssy, state.c_var_coefs, self.qf_info.qf)

                # Compute the acceptance probability
                self.log_mh = prior.log_ml_ratio(self.sse, state.sse, data.n)  # Marginal Likelihood
        return


def _trunc_normal(s):
    """N(0, s^2) truncated to (-1, 1), by rejection (s is small)"""
    u = 1.0
    while abs(u) >= 1:
        u = s * np.random.normal()
    return u


def _log_trunc_normal(u, s):
    z = stats.norm.cdf(1 / s) - stats.norm.cdf(-1 / s)
    return -0.5 * (u / s)**2 - np.log(s) - 0.5 * np.log(2 * np.pi) - np.log(z)


def _log_sphere(k):
    """log surface area of the unit sphere S^k in R^(k+1); |S^0| = 2"""
    return np.log(2) + (k + 1) / 2 * np.log(np.pi) - sp.special.gammaln((k + 1) / 2)


class bpprFeatProposal:
    """Reversible-jump move that adds one input to a ridge function or drops one, keeping the ridge
    (bpprState.update with specs.p_feat > 0).

    Add (m -> m+1 active inputs): pick a ridge uniformly among those that may grow (E_add of them)
    and a new input uniformly among the p - m it does not use; draw u from N(0, s_u^2) truncated to
    (-1, 1); the new direction is (sqrt(1 - u^2) alpha, u), the new input last, then the inputs are
    sorted. Drop (the reverse): pick a ridge uniformly among those with m+1 >= 2 inputs (E_drop of
    them) and one of its inputs uniformly; u is that input's component and the rest is
    renormalised. The first knot keeps its relative position in its prior range,
    knot0 = max_knot0 - v rg, a map whose Jacobian cancels the change in the knot's uniform prior
    density; the later knots are quantiles of the projection, as always. The number of spline
    columns, and so the Zellner-Siow factor, is unchanged.

    With BayesPPR's prior (number of inputs uniform on 1..n_act_max, inputs a uniform subset,
    direction uniform on the sphere) the log acceptance ratio of an add is
      dll + log C(p,m) - log C(p,m+1) + log|S^(m-1)| - log|S^m|
          + log E_add(x) - log E_drop(x') + log(p - m) - log(m + 1)
          - log q(u) + (m - 2)/2 log(1 - u^2)
    (the last term is the Jacobian of (alpha, u) -> alpha' on spheres), and that of a drop is minus
    the same expression for the reverse add. Only continuous ridges and inputs take part, and m + 1
    may reach n_act_max only when n_act_max = p: the birth move treats the inputs of a ridge with
    n_act_max < p inputs as drawn from its adaptive proposal, not uniformly, so that prior is not
    the one above."""
    def __init__(self, state, data, prior, specs, add):
        self.add = add
        self.valid = False
        p = data.p
        if np.any(data.feat_type != 'cont'):
            return
        cap = prior.n_act_max
        if cap < p:
            cap -= 1  # see the class docstring
        q = [j for j in state.idx_ridge_quant if state.ridge_type[j] == 'cont']
        grow = [j for j in q if state.n_act[j] < cap]
        shrink = [j for j in q if 2 <= state.n_act[j] <= cap]
        su = specs.feat_sd
        if add:
            if len(grow) == 0:
                return
            k = grow[np.random.randint(len(grow))]
            m = int(state.n_act[k])
            f0 = state.feat[k, :m].copy()
            a0 = state.proj_dir[k, :m].copy()
            free = np.setdiff1d(np.arange(p), f0)
            j = free[np.random.randint(len(free))]
            u = _trunc_normal(su)
            f1 = np.append(f0, j)
            a1 = np.append(np.sqrt(1 - u**2) * a0, u)
            o = np.argsort(f1, kind='stable')
            f1, a1 = f1[o], a1[o]
            e_add = len(grow)
            e_drop = len(shrink) + (k not in shrink)  # ridges that may shrink after the move
        else:
            if len(shrink) == 0:
                return
            k = shrink[np.random.randint(len(shrink))]
            m = int(state.n_act[k]) - 1  # inputs after the drop
            f1 = state.feat[k, :m + 1].copy()
            a1 = state.proj_dir[k, :m + 1].copy()
            i = np.random.randint(m + 1)
            j = f1[i]
            u = a1[i]
            if abs(u) >= 1:
                return
            f0 = np.delete(f1, i)
            a0 = np.delete(a1, i) / np.sqrt(1 - u**2)
            if m == 1:
                a0 = np.sign(a0)  # exact +-1 on S^0
            e_drop = len(shrink)
            e_add = len(grow) + (k not in grow)  # ridges that may grow after the move (k always may)
        # log acceptance of the add x(f0, a0) -> x'(f1, a1), less dll
        lx = (lchoose(p, m) - lchoose(p, m + 1) + _log_sphere(m - 1) - _log_sphere(m)
              + np.log(e_add) - np.log(e_drop) + np.log(p - m) - np.log(m + 1)
              - _log_trunc_normal(u, su) + (m - 2) / 2 * np.log(1 - u**2))
        if add:
            self.feat, self.proj_dir, self.n_act, self.log_extra = f1, a1, m + 1, lx
            fold, aold, fnew, anew = f0, a0, f1, a1
        else:
            self.feat, self.proj_dir, self.n_act, self.log_extra = f0, a0, m, -lx
            fold, aold, fnew, anew = f1, a1, f0, a0
        self.idx_ridge = k
        self.new_feat = j

        # first knot at the same relative position in its prior range
        pold = data.X_st[:, fold] @ aold
        mk0 = np.quantile(pold, prior.p_dat_max)
        rg0 = (mk0 - np.min(pold)) / prior.prob_relu
        v = (mk0 - state.knots[k, 0]) / rg0
        proj = data.X_st[:, fnew] @ anew
        mk1 = np.quantile(proj, prior.p_dat_max)
        rg1 = (mk1 - np.min(proj)) / prior.prob_relu
        knot0 = mk1 - v * rg1
        self.knots = np.append([knot0], np.quantile(proj[proj > knot0], prior.knot_quants))
        if len(np.unique(self.knots)) < len(self.knots):
            return
        self.ridge_basis, self.basis_mn = prior.centre(get_mns_basis(proj, self.knots))
        bi = state.basis_idx[k + 1]
        K = state.n_basis_total
        PtP = self.ridge_basis.T @ self.ridge_basis
        BtP = state.basis_mat.T @ self.ridge_basis
        self.BtB = state.BtB[:K, :K].copy()
        self.BtB[bi, :] = BtP.T
        self.BtB[:, bi] = BtP
        self.BtB[bi, bi] = PtP
        self.Bty = state.Bty[:K].copy()
        self.Bty[bi] = self.ridge_basis.T @ data.y
        self.valid = True
        return

    def get_log_mh(self, state, data, prior):
        self.qf_info = qf_info(self.BtB, self.Bty, prior.intercept)
        self.log_mh = None
        if self.qf_info.qf is not None and self.qf_info.qf < data.ssy:
            self.sse = get_sse(data.ssy, state.c_var_coefs, self.qf_info.qf)
            self.log_mh = prior.log_ml_ratio(self.sse, state.sse, data.n) + self.log_extra
        return


class bpprState:
    def __init__(self, data, prior, specs, s2_init=1.0):
        n_int = 1 if prior.intercept else 0
        # Current value of parameters
        self.n_ridge = 0  # Number of ridge functions
        self.n_act = np.zeros(prior.n_ridge_max, dtype=int) # Number of active features for jth ridge function
        self.feat = np.zeros([prior.n_ridge_max, prior.n_act_max], dtype=int)  # Features being used in jth ridge function
        self.proj_dir = np.zeros([prior.n_ridge_max, prior.n_act_max])  # Ridge directions
        self.knots = np.zeros([prior.n_ridge_max, prior.df_spline + 2]) # Location of knots for nsplines
        self.coefs = np.zeros([prior.df_spline * prior.n_ridge_max + 1]) # Basis coefficients
        if prior.intercept:
            self.coefs[0] = np.mean(data.y)
        self.s2 = s2_init if prior.s2_fixed is None else prior.s2_fixed # Error variance
        self.basis_mn = np.zeros([prior.n_ridge_max, prior.df_spline]) # Column means of centred bases (no intercept)
        if prior.prior_coefs == 'zs':
            self.var_coefs = prior.scale_var_coefs / prior.shape_var_coefs
            self.c_var_coefs = self.var_coefs / (self.var_coefs + 1.0)
        elif prior.prior_coefs == 'flat':
            self.var_coefs = np.nan
            self.c_var_coefs = 1.0        
           
        # Other things to track
        self.n_basis_ridge = [n_int] # Number of basis functions in each ridge function (first segment is the intercept, empty without one)
        self.n_basis_total = np.sum(self.n_basis_ridge)
        self.ridge_type = []
        self.idx_ridge_quant = []  # which ridge functions are quantitative?
        self.n_quant = 0  # how many ridge functions are quantitative?
        self.basis_mat = np.ones((data.n, n_int))  # Current basis matrix
        self.basis_idx = [slice(0, n_int)]  # Current indices of segments of basis functions
        self.BtB = np.zeros((prior.n_ridge_max * prior.df_spline + 1,
                             prior.n_ridge_max * prior.df_spline + 1))
        self.BtB[:self.n_basis_total, :self.n_basis_total] = self.basis_mat.T @ self.basis_mat
        self.Bty = np.zeros(prior.n_ridge_max * prior.df_spline + 1)
        self.Bty[:self.n_basis_total] = self.basis_mat.T @ data.y
        self.qf_info = qf_info(self.BtB[:self.n_basis_total, :self.n_basis_total],
                               self.Bty[:self.n_basis_total], prior.intercept)
        self.qf_info.get_inv_chol()

        self.sse = get_sse(data.ssy, self.c_var_coefs, self.qf_info.qf)
        self.log_mh_bd = 0.0
        self.log_mh_act_feat = 0.0
        self.n_prop = 0
        self.n_acc = 0
        
        self.idx = 0
        if specs.n_adapt > 0:
            self.phase = 'adapt'
        elif specs.n_burn > 0:
            self.phase = 'burn'
        else:
            self.phase = 'post-burn'
            
        self.w_n_act = specs.w_n_act.copy()
        self.w_n_act_norm = self.w_n_act / np.sum(self.w_n_act)
        self.w_feat = specs.w_feat.copy()
        self.w_feat_norm = self.w_feat / np.sum(self.w_feat)
        return

    def set_phase(self, specs):
        if specs.n_adapt > 0:
            self.phase = 'adapt'
        elif specs.n_burn > 0:
            self.phase = 'burn'
        else:
            self.phase = 'post-burn'
        return

    def set_y(self, data, y):
        """Replace the response. Only B'y and the quantities derived from it change, so the basis
        is not rebuilt."""
        data.set_y(y)
        K = self.n_basis_total
        self.Bty[:K] = self.basis_mat.T @ data.y
        self.qf_info.update_y(self.Bty[:K])
        self.sse = get_sse(data.ssy, self.c_var_coefs, self.qf_info.qf)
        return

    def load_draw(self, data, prior, draw, w_n_act=None, w_feat=None):
        """Set the chain to a saved draw (as from snapshot()), rebuilding its basis"""
        n_int = 1 if prior.intercept else 0
        self.n_ridge = int(draw.n_ridge)
        self.n_act = draw.n_act.copy()
        self.feat = draw.feat.copy()
        self.proj_dir = draw.proj_dir.copy()
        self.knots = draw.knots.copy()
        self.coefs = draw.coefs.copy()
        if prior.s2_fixed is None:
            self.s2 = draw.s2
        if prior.prior_coefs == 'zs':
            self.var_coefs = draw.var_coefs
            self.c_var_coefs = self.var_coefs / (self.var_coefs + 1.0)
        self.ridge_type = list(draw.ridge_type)
        self.n_basis_ridge = [n_int]
        self.basis_idx = [slice(0, n_int)]
        self.idx_ridge_quant = []
        blocks = [np.ones((data.n, n_int))]
        for j in range(self.n_ridge):
            n_act = self.n_act[j]
            feat = self.feat[j, :n_act]
            if self.ridge_type[j] == 'cont':
                B = get_mns_basis(data.X_st[:, feat] @ self.proj_dir[j, :n_act], self.knots[j])
            elif self.ridge_type[j] == 'disc':
                B = (data.X_st[:, feat] @ self.proj_dir[j, :n_act])[:, None]
            else:
                B = get_cat_basis(data.X_st[:, feat])
            B, mn = prior.centre(B)
            if mn is not None:
                self.basis_mn[j, :len(mn)] = mn
            if self.ridge_type[j] != 'cat':
                self.idx_ridge_quant.append(j)
            start = self.basis_idx[-1].stop
            self.basis_idx.append(slice(start, start + B.shape[1]))
            self.n_basis_ridge.append(B.shape[1])
            blocks.append(B)
        self.n_quant = len(self.idx_ridge_quant)
        self.basis_mat = np.hstack(blocks)
        self.n_basis_total = int(np.sum(self.n_basis_ridge))
        K = self.n_basis_total
        self.BtB[:K, :K] = self.basis_mat.T @ self.basis_mat
        self.Bty[:K] = self.basis_mat.T @ data.y
        self.qf_info = qf_info(self.BtB[:K, :K], self.Bty[:K], prior.intercept)
        assert self.qf_info.qf is not None, 'the basis of the saved draw is singular or badly conditioned'
        self.qf_info.get_inv_chol()
        self.sse = get_sse(data.ssy, self.c_var_coefs, self.qf_info.qf)
        self.log_mh_bd = get_log_mh_bd(self.n_ridge, self.n_quant, prior.n_ridge_max) if self.n_ridge > 0 else 0.0
        if w_n_act is not None:
            self.w_n_act = np.asarray(w_n_act, dtype=float).copy()
            self.w_n_act_norm = self.w_n_act / np.sum(self.w_n_act)
        if w_feat is not None:
            self.w_feat = np.asarray(w_feat, dtype=float).copy()
            self.w_feat_norm = self.w_feat / np.sum(self.w_feat)
        return

    def snapshot(self):
        """Copy of the current parameters, in the form written to bpprSamples"""
        return SimpleNamespace(n_ridge=self.n_ridge, ridge_type=self.ridge_type.copy(),
                               n_act=self.n_act.copy(), feat=self.feat.copy(),
                               proj_dir=self.proj_dir.copy(), knots=self.knots.copy(),
                               coefs=self.coefs.copy(), s2=self.s2, var_coefs=self.var_coefs,
                               basis_mn=self.basis_mn.copy(), idx=None)

    def fitted(self):
        """Current mean function at the training inputs"""
        return self.basis_mat @ self.coefs[:self.n_basis_total]

    def acceptBirth(self, prop, adapt_act_feat):
        self.n_ridge += 1
        self.n_act[prop.idx_ridge] = prop.n_act
        self.feat[prop.idx_ridge, :prop.n_act] = prop.feat.copy()
        self.knots[prop.idx_ridge, :] = prop.knots.copy()
        self.proj_dir[prop.idx_ridge, :prop.n_act] = prop.proj_dir.copy()
        if prop.basis_mn is not None:
            self.basis_mn[prop.idx_ridge, :prop.n_basis] = prop.basis_mn

        if prop.ridge_type != 'cat':
            self.idx_ridge_quant.append(prop.idx_ridge)
            self.n_quant = prop.n_quant
        self.ridge_type.append(prop.ridge_type)

        self.basis_idx.append(prop.basis_idx)
        self.n_basis_ridge.append(prop.n_basis)
        self.n_basis_total += prop.n_basis
        self.basis_mat = np.append(self.basis_mat, prop.ridge_basis, axis=1)

        # Update weights
        if adapt_act_feat:
            self.w_n_act[prop.n_act-1] += 1
            self.w_n_act_norm = self.w_n_act/np.sum(self.w_n_act)
            self.w_feat[prop.feat] += 1
            self.w_feat_norm = self.w_feat/np.sum(self.w_feat)

        self.qf_info = prop.qf_info
        if self.phase != 'adapt':
            self.qf_info.get_inv_chol()
        self.sse = prop.sse
        self.log_mh_bd = prop.log_mh_bd
        return
    
    def acceptDeath(self, prop, adapt_act_feat):
        self.n_basis_total -= prop.n_basis
        self.n_ridge -= 1
        if self.ridge_type[prop.idx_ridge] != 'cat':
            self.n_quant -= 1
            self.idx_ridge_quant.remove(prop.idx_ridge)

        for k in range(len(self.idx_ridge_quant)):
            if self.idx_ridge_quant[k] > prop.idx_ridge:
                self.idx_ridge_quant[k] -= 1
            
        del self.ridge_type[prop.idx_ridge]
        
        self.basis_mat = np.delete(self.basis_mat, self.basis_idx[prop.idx_ridge+1], axis=1)
        self.BtB[:self.n_basis_total, :self.n_basis_total] = self.BtB[np.ix_(prop.idx_basis, prop.idx_basis)].copy()
        self.Bty[:self.n_basis_total] = self.Bty[prop.idx_basis].copy()

        for j in range(prop.idx_ridge, self.n_ridge):
            self.n_act[j] = self.n_act[j + 1].copy()
            self.feat[j] = self.feat[j + 1].copy()
            self.knots[j] = self.knots[j + 1].copy()
            self.proj_dir[j] = self.proj_dir[j + 1].copy()
            self.basis_mn[j] = self.basis_mn[j + 1].copy()
            self.basis_idx[j + 1] = slice(self.basis_idx[j + 2].start - self.n_basis_ridge[prop.idx_ridge + 1],
                                          self.basis_idx[j + 2].stop - self.n_basis_ridge[prop.idx_ridge + 1]
                                          )

        del self.basis_idx[-1]
        del self.n_basis_ridge[prop.idx_ridge + 1]

        # Update weights
        if adapt_act_feat:
            self.w_feat = prop.w_feat.copy()
            self.w_feat_norm = prop.w_feat_norm.copy()
            self.w_n_act[prop.n_act-1] -= 1
            self.w_n_act_norm = self.w_n_act/np.sum(self.w_n_act)

        self.qf_info = prop.qf_info
        if self.phase != 'adapt':
            self.qf_info.get_inv_chol()
        self.sse = prop.sse
        self.log_mh_bd = prop.log_mh_bd
        return
    
    def acceptFeat(self, prop, adapt_act_feat):
        """Install an add-input or drop-input move (bpprFeatProposal)"""
        k = prop.idx_ridge
        m0 = self.n_act[k]
        self.n_act[k] = prop.n_act
        self.feat[k, :] = 0
        self.feat[k, :prop.n_act] = prop.feat
        self.proj_dir[k, :] = 0
        self.proj_dir[k, :prop.n_act] = prop.proj_dir
        self.knots[k, :] = prop.knots
        if prop.basis_mn is not None:
            self.basis_mn[k, :len(prop.basis_mn)] = prop.basis_mn
        K = self.n_basis_total
        self.BtB[:K, :K] = prop.BtB
        self.Bty[:K] = prop.Bty
        self.basis_mat[:, self.basis_idx[k + 1]] = prop.ridge_basis
        if adapt_act_feat:
            # the weights count the inputs of the current ridges
            self.w_n_act[m0 - 1] -= 1
            self.w_n_act[prop.n_act - 1] += 1
            self.w_n_act_norm = self.w_n_act / np.sum(self.w_n_act)
            self.w_feat[prop.new_feat] += 1 if prop.add else -1
            self.w_feat_norm = self.w_feat / np.sum(self.w_feat)
        self.qf_info = prop.qf_info
        if self.phase != 'adapt':
            self.qf_info.get_inv_chol()
        self.sse = prop.sse
        return

    def acceptChange(self, prop):
        self.knots[prop.idx_ridge, :] = prop.knots.copy()
        self.proj_dir[prop.idx_ridge, :prop.n_act] = prop.proj_dir.copy()
        if prop.basis_mn is not None:
            self.basis_mn[prop.idx_ridge, :len(prop.basis_mn)] = prop.basis_mn

        self.BtB[:self.n_basis_total, :self.n_basis_total] = prop.BtB.copy()
        self.Bty[:self.n_basis_total] = prop.Bty.copy()
        self.basis_mat[:, self.basis_idx[prop.idx_ridge + 1]] = prop.ridge_basis.copy()

        self.qf_info = prop.qf_info
        if self.phase != 'adapt':
            self.qf_info.get_inv_chol()
        self.sse = prop.sse
        return
    
    def sampleSDResid(self, data, prior):
        """The draw is skipped, keeping s2, when the inverse-gamma rate is not positive (sse = 0:
        y is fitted exactly, or is zero)"""
        if prior.s2_fixed is not None:
            self.s2 = prior.s2_fixed
        elif prior.jeffreys:
            if self.sse > 0 and np.isfinite(self.sse):
                self.s2 = 1/np.random.gamma(data.n/2, 2/self.sse)
        else:
            rate = prior.s2_rate + self.sse/2
            if rate > 0 and np.isfinite(rate):
                self.s2 = 1/np.random.gamma(prior.s2_shape + data.n/2, 1/rate)
        return
    
    def sampleCoefs(self):
        self.coefs[:self.n_basis_total] = (self.c_var_coefs * self.qf_info.ls_est +
                                          np.sqrt(self.c_var_coefs * self.s2) * self.qf_info.inv_chol @ np.random.normal(size = self.n_basis_total)
                                          )
        return
    
    def sampleVarCoefs(self, data, prior):
        qf_comp = self.qf_info.chol @ self.coefs[:self.n_basis_total]
        qf = qf_comp.T @ qf_comp
        
        self.var_coefs = 1/np.random.gamma(prior.shape_var_coefs + self.n_basis_total/2,
                                           1 / (prior.scale_var_coefs + qf/(2*self.s2))
                                           )
        self.c_var_coefs = self.var_coefs / (self.var_coefs + 1)
        self.sse = get_sse(data.ssy, self.c_var_coefs, self.qf_info.qf)
        return
    
    def update(self, data, prior, specs, sample_params=None):
        """One RJMCMC move, then (if sample_params; by default outside the adapt phase) Gibbs draws
        of the residual variance, coefficients and their prior variance"""
        if sample_params is None:
            sample_params = self.phase != 'adapt'
        if specs.p_feat > 0 and np.random.uniform() < specs.p_feat:
            # add or drop one input of a ridge (bpprFeatProposal)
            prop = bpprFeatProposal(self, data, prior, specs, np.random.uniform() < 0.5)
            if prop.valid:
                prop.get_log_mh(self, data, prior)
                if prop.log_mh is not None and np.log(np.random.uniform()) < prop.log_mh:
                    self.acceptFeat(prop, specs.adapt_act_feat)
                    self.n_acc += 1
            move_type = 'feat'
        else:
            move_type = get_move_type(self.n_ridge, self.n_quant, prior.n_ridge_max)

        if move_type == 'birth':  
            # Generate birth proposal
            prop = bpprBirthProposal(self, data, prior, specs)
            if prop.ridge_basis is not None:
                # update quadratic forms just in case proposal is accepted
                self.BtB[:self.n_basis_total, prop.basis_idx] = prop.BtP.copy()
                self.BtB[prop.basis_idx, :self.n_basis_total] = prop.BtP.T.copy()
                self.BtB[prop.basis_idx, prop.basis_idx] = prop.PtP.copy()
                self.Bty[prop.basis_idx] = prop.Pty.copy()
                
                # Calculate log(MH acceptance probability)
                prop.get_log_mh(self, data, prior)
        
                if prop.log_mh is not None:
                    if np.log(np.random.uniform()) < prop.log_mh:
                        self.acceptBirth(prop, specs.adapt_act_feat)
                        self.n_acc += 1
    
        elif move_type == 'death':  # Death step
            # Generate death proposal
            prop = bpprDeathProposal(self, data, prior, specs)
            
            # Calculate log(MH acceptance probability)
            prop.get_log_mh(self, data, prior)
    
            if prop.log_mh is not None:
                if np.log(np.random.uniform()) < prop.log_mh:
                    self.acceptDeath(prop, specs.adapt_act_feat)
                    self.n_acc += 1
    
        elif move_type == 'change':  # Change Step
            # Generate change proposal (local: keep the direction, nudge the first knot)
            local = specs.p_local > 0 and np.random.uniform() < specs.p_local
            prop = bpprChangeProposal(self, data, prior, specs, local)
            if prop.ridge_basis is not None:
                # Calculate log(MH acceptance probability)
                prop.get_log_mh(self, data, prior)
        
                if prop.log_mh is not None:
                    if np.log(np.random.uniform()) < prop.log_mh:
                        self.acceptChange(prop)
                        self.n_acc += 1
        self.n_prop += 1

        if sample_params:
            if getattr(self.qf_info, 'inv_chol', None) is None:
                self.qf_info.get_inv_chol()
            self.sampleSDResid(data, prior)
    
            self.sampleCoefs()
    
            if prior.prior_coefs == 'zs':
                self.sampleVarCoefs(data, prior)
        return
    
    
class bpprSamples:
    def __init__(self, prior, specs, state0=None):
        self.n_ridge = np.zeros(specs.n_keep, dtype=int)  # Number of ridge functions
        self.ridge_type = [None] * specs.n_keep
        self.n_act = np.zeros([specs.n_keep, prior.n_ridge_max], dtype=int) # Number of active features for jth ridge function
        self.feat = np.zeros([specs.n_keep, prior.n_ridge_max, prior.n_act_max], dtype=int)  # Features being used in jth ridge function
        self.proj_dir = np.zeros([specs.n_keep, prior.n_ridge_max, prior.n_act_max])  # Ridge directions
        self.knots = np.zeros([specs.n_keep, prior.n_ridge_max, prior.df_spline + 2]) # Location of knots for nsplines
        self.coefs = np.zeros([specs.n_keep, prior.df_spline * prior.n_ridge_max + 1]) # Basis coefficients
        self.s2 = np.zeros(specs.n_keep) # Error variance
        if prior.prior_coefs == 'zs':
            self.var_coefs = np.zeros(specs.n_keep)
        elif prior.prior_coefs == 'flat':
            self.var_coefs = None
        if prior.intercept:
            self.basis_mn = None
        else:
            self.basis_mn = np.zeros([specs.n_keep, prior.n_ridge_max, prior.df_spline])

        if state0 is not None:
            self.writeState(state0)
        return
    
    def writeState(self, state):
        self.n_ridge[state.idx] = state.n_ridge
        self.ridge_type[state.idx] = state.ridge_type.copy()
        self.n_act[state.idx] = state.n_act.copy()
        self.feat[state.idx] = state.feat.copy()
        self.proj_dir[state.idx] = state.proj_dir.copy()
        self.knots[state.idx] = state.knots.copy()
        self.coefs[state.idx] = state.coefs.copy()
        self.s2[state.idx] = state.s2
        if self.var_coefs is not None:
            self.var_coefs[state.idx] = state.var_coefs
        if self.basis_mn is not None:
            self.basis_mn[state.idx] = state.basis_mn.copy()
        return

    def draw(self, k):
        """Draw k as a state snapshot"""
        return SimpleNamespace(n_ridge=self.n_ridge[k], ridge_type=list(self.ridge_type[k]),
                               n_act=self.n_act[k].copy(), feat=self.feat[k].copy(),
                               proj_dir=self.proj_dir[k].copy(), knots=self.knots[k].copy(),
                               coefs=self.coefs[k].copy(), s2=self.s2[k],
                               var_coefs=None if self.var_coefs is None else self.var_coefs[k],
                               idx=None)


class bpprSampler:
    """A persistent BayesPPR chain that can be advanced a few iterations at a time, with a response
    that may change between calls (for BayesPPR as one block of a larger Gibbs sampler). Replacing
    the response with set_y() costs O(nK) for K basis functions and does not rebuild the basis."""
    def __init__(self, data, prior, specs, state):
        self.data = data
        self.prior = prior
        self.specs = specs
        self.state = state
        self.draws = []
        return

    def set_y(self, y):
        """Replace the response"""
        self.state.set_y(self.data, y)
        return self

    def step(self, k=1, sample_params=True):
        """k RJMCMC iterations, each followed (if sample_params) by Gibbs draws of the parameters"""
        for _ in range(k):
            self.state.update(self.data, self.prior, self.specs, sample_params)
        return self

    def fitted(self):
        """Current mean function at the training inputs"""
        return self.state.fitted()

    def s2(self):
        """Current residual variance"""
        return self.state.s2

    def accept_rate(self):
        return self.state.n_acc / max(self.state.n_prop, 1)

    def save(self):
        """Store the current parameters as a draw"""
        self.draws.append(self.state.snapshot())
        return self

    def n_saved(self):
        return len(self.draws)

    def clear_saved(self):
        self.draws = []
        return self

    def to_model(self):
        """The stored draws as a bpprModel"""
        specs = copy.copy(self.specs)
        specs.n_keep = len(self.draws)
        samples = bpprSamples(self.prior, specs)
        for k, d in enumerate(self.draws):
            d.idx = k
            samples.writeState(d)
        model = bpprModel(copy.copy(self.data), self.prior, specs, samples)
        model.w_n_act = self.state.w_n_act.copy()
        model.w_feat = self.state.w_feat.copy()
        return model


class bpprModel:
    """The model structure, including the current RJMCMC state and previous saved states; with methods for saving the
        state, plotting MCMC traces, and predicting"""
    def __init__(self, data, prior, specs, samples):
        self.data = data
        self.prior = prior
        self.specs = specs
        self.samples = samples
        self.sampler = None  # the live chain, with bppr(keep_sampler=True)
        self.w_n_act = specs.w_n_act  # adapted proposal weights at the end of the chain
        self.w_feat = specs.w_feat
        return

    def predict(self, newdata, mcmc_use=None):
        newdata = np.asarray(newdata, dtype=float)
        n, p = np.shape(newdata)
        assert p == self.data.p, "'newdata' must have the same number of columns as the training data"

        newdata_s = self.data.standardize(newdata)

        if mcmc_use is None:
            mcmc_use = np.arange(self.specs.n_keep)
        else:
            mcmc_use = np.atleast_1d(np.asarray(mcmc_use, dtype=int))
            assert mcmc_use.min() >= 0 and mcmc_use.max() < self.specs.n_keep, "invalid 'mcmc_use'"
        n_use = len(mcmc_use)

        intercept = getattr(self.prior, 'intercept', True)
        n_int = 1 if intercept else 0
        ridge_basis = [None] * max(int(np.max(self.samples.n_ridge)), 1)
        preds = np.zeros((n_use, n))
        for i in range(n_use):
            idx = mcmc_use[i]
            idx_prev = mcmc_use[i-1]
            preds[i] = self.samples.coefs[idx, 0] if intercept else 0.0
            calc_all_bases = (i == 0) or (self.samples.n_ridge[idx] != self.samples.n_ridge[idx_prev])
            if self.samples.n_ridge[idx] > 0:
                basis_idx = slice(0, n_int)
                for j in range(self.samples.n_ridge[idx]):
                    ridge_type = self.samples.ridge_type[idx][j]
                    n_act = self.samples.n_act[idx][j]
                    feat = self.samples.feat[idx][j][:n_act].copy()
                    proj_dir = self.samples.proj_dir[idx][j][:n_act].copy()
                    knots = self.samples.knots[idx][j].copy()

                    # Does this ridge function differ from the one already computed for
                    # index j? Only compare fields that are meaningful for its type --
                    # proj_dir and knots are nan for 'cat', and knots are nan for 'disc'.
                    changed = calc_all_bases or (
                        ridge_type != self.samples.ridge_type[idx_prev][j] or
                        n_act != self.samples.n_act[idx_prev][j] or
                        np.any(feat != self.samples.feat[idx_prev][j][:n_act])
                        )
                    if not changed and ridge_type != 'cat':
                        changed = np.any(proj_dir != self.samples.proj_dir[idx_prev][j][:n_act])
                    if not changed and ridge_type == 'cont':
                        changed = np.any(knots != self.samples.knots[idx_prev][j])

                    if ridge_type == 'cont':
                        basis_idx = slice(basis_idx.stop, basis_idx.stop + self.prior.df_spline)
                        if changed:
                            proj = newdata_s[:, feat] @ proj_dir
                            ridge_basis[j] = get_mns_basis(proj, knots) # Get basis function
                    else: # No continuous features in this basis
                        basis_idx = slice(basis_idx.stop, basis_idx.stop + 1)
                        if changed:
                            if ridge_type == 'cat': # all categorical features in this basis
                                ridge_basis[j] = get_cat_basis(newdata_s[:, feat])
                            else:  # some discrete quantitative features in this basis
                                ridge_basis[j] = (newdata_s[:, feat] @ proj_dir)[:, None]
                    # Add predictions for jth basis function
                    if intercept:
                        preds[i] += ridge_basis[j] @ self.samples.coefs[idx, basis_idx]
                    else:
                        nb = basis_idx.stop - basis_idx.start
                        preds[i] += (ridge_basis[j] - self.samples.basis_mn[idx, j, :nb]) @ self.samples.coefs[idx, basis_idx]

        return preds
    
    def sobol(self, mcmc_use="last", n_mc=2**12):
        if mcmc_use == "last":
            mcmc_use = [self.specs.n_keep - 1]
        elif mcmc_use == "all":
            mcmc_use = list(range(self.specs.n_keep))
        elif type(mcmc_use) is np.ndarray:
            mcmc_use = list(mcmc_use.astype(int))
        elif type(mcmc_use) is int:
            mcmc_use = [mcmc_use]

        # Generate random samples of parameters according to Saltelli (2010) method.
        qrng = stats.qmc.Sobol(d=2 * self.data.p, scramble=True)
        base_sequence = qrng.random(n_mc)
        saltelli_sequence = np.zeros([(self.data.p + 2) * n_mc, self.data.p])

        idx = 0
        for i in range(n_mc):
            # Copy matrix "A"
            for j in range(self.data.p):
                saltelli_sequence[idx, j] = base_sequence[i, j]
            idx += 1

            # Cross-sample elements of "B" into "A"
            for k in range(self.data.p):
                for j in range(self.data.p):
                    if (j == k):
                        saltelli_sequence[idx, j] = base_sequence[i, j + self.data.p]
                    else:
                        saltelli_sequence[idx, j] = base_sequence[i, j]
                idx += 1

            # Copy matrix "B"
            for j in range(self.data.p):
                saltelli_sequence[idx, j] = base_sequence[i, j + self.data.p]
            idx += 1

        xmin = np.min(self.data.X, axis=0)
        xrange = np.max(self.data.X, axis=0) - xmin
        saltelli_sequence *= xrange
        saltelli_sequence += xmin
        NY = saltelli_sequence.shape[0]

        # Evaluate model at those param values
        mod_at_all_params = self.predict(saltelli_sequence, 
                                         mcmc_use=np.array(mcmc_use))
        del saltelli_sequence
    
        step = 2 + self.data.p
        mod_at_A = mod_at_all_params[:, 0:NY:step].copy()
        mod_at_B = mod_at_all_params[:, (step-1):NY:step].copy()
        mod_at_AB = [
            mod_at_all_params[:, (j + 1):NY:step].copy()
            for j in range(self.data.p)
        ]

        del mod_at_all_params

        first_order = np.zeros((len(mcmc_use), self.data.p))
        total_order = np.zeros((len(mcmc_use), self.data.p))
        
        for j in range(self.data.p):
            first_order[:, j] = np.mean(
                mod_at_B * (mod_at_AB[j] - mod_at_A), axis=1
            )

            total_order[:, j] = 0.5 * np.mean(
                (mod_at_A - mod_at_AB[j]) ** 2, axis=1
            )

        # Get all mcmc samples
        self.first_order_sobol = first_order
        self.total_order_sobol = total_order

        return
    
    def plot_sobol(self, labels=None, file=None):
        if labels is None:
            labels = ['v' + str(j+1) for j in range(self.data.p)]
        
        lightblue = (0.55, 0.65, 0.8)
        darkgrey = (0.15, 0.15, 0.15)
        
        # First-order Sobol'
        first_order = np.mean(self.first_order_sobol, axis=0)
        normalized_first_order = first_order / first_order.sum()
        
        # Total-order Sobol'
        total_order = np.mean(self.total_order_sobol, axis=0)
        
        # Creating first-order barplot
        fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(10, 4))
        
        ax1.set_xlabel('Input Variable')
        ax1.set_ylabel("Sobol' Index")
        ax1.set_title("First-Order Sobol' Index")
        ax1.bar(labels, first_order, color=darkgrey)

        # Instantiate a second axes that shares the same x-axis
        ax2 = ax1.twinx()  
        ax2.set_ylabel("Normalized Sobol' Index")
        ax2.plot(labels, normalized_first_order, marker='', linestyle='None')
        ax2.set_ylim(0, normalized_first_order.max()*1.05)
        
        # Creating total-order barplot        
        ax3.set_xlabel('Input Variable')
        ax3.set_ylabel("Total Sobol'")
        ax3.set_title("Total-Order Sobol' Index")
        ax3.bar(labels, total_order, color=lightblue, label='Higher-Order')
        ax3.bar(labels, first_order, color=darkgrey, label='First-Order')
        ax3.legend()        
    
        plt.tight_layout()
    
        if file is not None:
            plt.savefig(file)
        else:
            plt.show()

        plt.close(fig)
        
        return
    
    
    def plot(self, X_test=None, y_test=None, n_plot=None, coverage_target=0.95, file=None):
        # Get X and y
        if (X_test is None and y_test is not None) or (X_test is not None and y_test is None):
            raise ValueError("Both X_test and y_test should be specified or left as None.")
        
        if X_test is None:
            X = self.data.X.copy()
        else:
            X = X_test.copy()
            
        if y_test is None:
            y = self.data.y.copy()
        else:
            y = y_test.copy()
            
        n = len(y)
        if n_plot is None:
            n_plot = min(n, 1000)
        elif n_plot == 'all':
            n_plot = n
        elif n_plot > n:
            n_plot = n
        
        if n_plot < n:
            idx_plot = np.random.choice(n, n_plot, replace=False)
        else:
            idx_plot = np.arange(n)
        
        # Get predictions
        mn_samples = self.predict(X)
        post_mn = np.mean(mn_samples, axis=0)
        resid = y - post_mn
        bias = np.mean(resid)
        rmse = np.sqrt(np.mean(resid**2))  # includes bias, unlike np.std(resid)
        sd_resid = np.std(resid)
        R_squared = 1 - rmse**2 / np.var(y)
        
        # Get uq
        sd_samples = np.repeat(np.sqrt(self.samples.s2), n).reshape(mn_samples.shape)
        y_samples = np.random.normal(mn_samples, sd_samples)
        q_lower = (1.0 - coverage_target)/2.0
        q_upper = (1.0 + coverage_target)/2.0
        post_lower = np.quantile(y_samples, q_lower, axis=0)
        post_upper = np.quantile(y_samples, q_upper, axis=0)
        coverage_est = np.mean(np.logical_and(
            y >= post_lower,
            y <= post_upper
            ))
        # post_mn averages the noiseless predictions while the bounds are quantiles of
        # the noisy draws, so with few posterior samples post_mn can fall outside them.
        # Clip (after estimating coverage) so the errorbar deltas are never negative.
        post_lower_plot = np.minimum(post_lower, post_mn)
        post_upper_plot = np.maximum(post_upper, post_mn)
        
        # make plots
        fig = plt.figure(figsize=(8, 6), dpi=100.0)
        lightblue = (0.55, 0.65, 0.8)
        darkgrey = (0.15, 0.15, 0.15)
        
        # Predicted v. actual
        fig.add_subplot(2, 2, 1)
        plt.scatter(
            y[idx_plot], post_mn[idx_plot],
            color=lightblue,
            s=15,
            alpha=0.5
            )
        ax = plt.gca() # get the current axis
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.axline([0, 0], [1, 1], color=darkgrey)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        plt.xlabel('Actual Response')
        plt.ylabel('Predicted Response')
        plt.title(f'Accuracy: RMSE = {rmse:.{3}g}, $R^2 = ${R_squared:.{3}f}')
        
        # Prediction Intervals
        fig.add_subplot(2, 2, 2)
        idx_sort = np.argsort(post_mn[idx_plot])
        plt.errorbar(list(range(n_plot)), post_mn[idx_plot][idx_sort],
                     [post_mn[idx_plot][idx_sort] - post_lower_plot[idx_plot][idx_sort],
                      post_upper_plot[idx_plot][idx_sort] - post_mn[idx_plot][idx_sort]],
                     fmt='none', color=lightblue,
                     label="Uncertainty Bound",
                     zorder=1)
        plt.scatter(list(range(n_plot)), y[idx_plot][idx_sort],
                    s=5, color='firebrick',
                    label = 'Actual Response', zorder=2, alpha=0.5)
        plt.plot(list(range(n_plot)), post_mn[idx_plot][idx_sort],
                    color=darkgrey, label = 'Predicted Response', zorder=3)
        plt.xlabel('Index')
        plt.ylabel('Response')
        plt.title(f'{100*coverage_target:.{1}f}% Intervals: Coverage = {100*coverage_est:.{1}f}%')
        plt.legend()
                
        # Residuals v. Predicted
        fig.add_subplot(2, 2, 3)
        plt.scatter(
            post_mn[idx_plot], resid[idx_plot],
            color=lightblue,
            s=15,
            alpha=0.5
            )
        plt.axhline(y = 0, color = darkgrey)
        plt.xlabel('Predicted Response')
        plt.ylabel('Residual')
        plt.title('Equal Variance and Lack of Trend')
        
        # Histogram of Residuals
        fig.add_subplot(2, 2, 4)
        xx = np.linspace(min(resid), max(resid), 100)
        norm_pdf_xx = stats.norm.pdf(xx, bias, sd_resid)
        plt.hist(
            resid,
            color = lightblue,
            edgecolor=darkgrey,
            density=True,
            bins=25,
            alpha=0.85
            )
        plt.plot(xx, norm_pdf_xx,
                 linewidth=2,
                 color=darkgrey
                 )
        plt.xlabel('Residual')
        plt.ylabel('Density')
        plt.title('Normality')
        
        fig.tight_layout()

        if file is not None:
            plt.savefig(file)
        else:
            plt.show()

        plt.close(fig)
        
        return
    
    def traceplot(self, file=None):
        # make plots
        fig = plt.figure(figsize=(8, 6), dpi=100.0)
        lightblue = (0.55, 0.65, 0.8)
        darkgrey = (0.15, 0.15, 0.15)

        def trace_panel(position, chain, ylabel, name):
            fig.add_subplot(2, 2, position)
            plt.plot(
                chain,
                color=lightblue,
                label = 'Samples'
                )
            plt.axhline(y = np.mean(chain),
                        color = darkgrey, label = 'Mean')
            plt.xlabel('MCMC Iteration')
            plt.ylabel(ylabel)
            ess = effective_sample_size(chain)
            rhat = calculate_rhat(split_chain_into_subchains(chain, 4))
            if np.isnan(rhat):
                plt.title(f'{name}: ESS = {ess:.{0}f}, $\\hat{{R}}$ = NA')
            else:
                plt.title(f'{name}: ESS = {ess:.{0}f}, $\\hat{{R}}$ = {rhat:.{3}f}')
            plt.legend()
            return

        # Number of ridge functions
        trace_panel(1, self.samples.n_ridge, 'Number of Ridge Functions', 'n_ridge')

        # Residual Variance
        trace_panel(2, self.samples.s2, 'Residual Variance', 's2')

        # Coefficient Variance (not sampled under the flat prior)
        if self.samples.var_coefs is not None:
            trace_panel(3, self.samples.var_coefs, 'Variance of Basis Coefficients', 'var_coefs')

        fig.tight_layout()

        if file is not None:
            plt.savefig(file)
        else:
            plt.show()

        plt.close(fig)
        
        return


def bppr(X, y, n_ridge_mean=10.0, n_ridge_max=None, n_act_max=None,
         df_spline=4, prob_relu=2/3, prior_coefs="zs", shape_var_coefs=None,
         scale_var_coefs=None, n_dat_min=None, scale_proj_dir_prop=None,
         adapt_act_feat=True, w_n_act=None, w_feat=None, n_post=1000,
         n_burn=9000, n_adapt=0, n_thin=1, silent=False, intercept=True,
         s2_shape=0.0, s2_rate=0.0, s2_fixed=None, keep_sampler=False):
    """Fit a BayesPPR model by RJMCMC.

    intercept=False drops the intercept and centres every ridge function's basis at its training
    means, so each draw of f averages zero over the training inputs. s2_shape, s2_rate give an
    inverse-gamma prior on the residual variance (0, 0 is the improper 1/s2 prior), and s2_fixed
    fixes it. With keep_sampler=True the model keeps the live chain in model.sampler, which
    bppr_resume() continues without rebuilding it."""
    sampler = bppr_sampler(X, y, n_ridge_mean=n_ridge_mean, n_ridge_max=n_ridge_max, n_act_max=n_act_max,
                           df_spline=df_spline, prob_relu=prob_relu, prior_coefs=prior_coefs,
                           shape_var_coefs=shape_var_coefs, scale_var_coefs=scale_var_coefs,
                           n_dat_min=n_dat_min, scale_proj_dir_prop=scale_proj_dir_prop,
                           adapt_act_feat=adapt_act_feat, w_n_act=w_n_act, w_feat=w_feat,
                           n_post=n_post, n_burn=n_burn, n_adapt=n_adapt, n_thin=n_thin,
                           intercept=intercept, s2_shape=s2_shape, s2_rate=s2_rate, s2_fixed=s2_fixed)
    _run_chain(sampler, silent)
    model = sampler.to_model()
    if keep_sampler:
        model.sampler = sampler
    return model


def bppr_sampler(X, y, n_ridge_mean=10.0, n_ridge_max=None, n_act_max=None,
                 df_spline=4, prob_relu=2/3, prior_coefs="zs", shape_var_coefs=None,
                 scale_var_coefs=None, n_dat_min=None, scale_proj_dir_prop=None,
                 adapt_act_feat=True, w_n_act=None, w_feat=None, intercept=True,
                 s2_shape=0.0, s2_rate=0.0, s2_fixed=None, s2_init=1.0,
                 p_local=0.0, local_width=0.05, p_feat=0.0, feat_sd=0.1,
                 n_post=1, n_burn=0, n_adapt=0, n_thin=1):
    """Set up an updatable BayesPPR chain (a bpprSampler) at its initial state, without running it.
    Advance it with step(), replace the response with set_y(), store draws with save() and get a
    bpprModel of the stored draws with to_model(). n_post, n_burn, n_adapt and n_thin are only
    used by bppr().

    Optional extra moves (the defaults, 0, leave the sampler unchanged):
      p_local      probability that a change move is local: the direction is kept and the first
                   knot moves by a uniform step of at most local_width (default 0.05) times the
                   width of its prior range
      p_feat       probability that an update adds an input to a ridge function or drops one,
                   keeping the ridge (see bpprFeatProposal)
      feat_sd      sd of the new input's direction component in an add (default 0.1)"""
    assert 0 <= p_local <= 1, 'p_local must be in [0, 1]'
    assert 0 <= p_feat <= 1, 'p_feat must be in [0, 1]'
    assert local_width > 0, 'local_width must be positive'
    assert feat_sd > 0, 'feat_sd must be positive'
    # Organize input into data, prior, and specs
    data = bpprData(X, y)
    prior = bpprPrior(n_ridge_mean, n_ridge_max, n_act_max, df_spline,
                      prob_relu, prior_coefs, shape_var_coefs, scale_var_coefs,
                      n_dat_min, intercept, s2_shape, s2_rate, s2_fixed)
    specs = bpprSpecs(n_post, n_burn, n_adapt, n_thin, w_n_act, w_feat,
                      adapt_act_feat, scale_proj_dir_prop)

    # Pre-processing
    data.summarize(prior)
    prior.calibrate(data)
    specs.calibrate(data, prior)
    specs.p_local, specs.local_width = p_local, local_width
    specs.p_feat, specs.feat_sd = p_feat, feat_sd

    # Initialize the state of the Markov Chain
    state = bpprState(data, prior, specs, s2_init)
    return bpprSampler(data, prior, specs, state)


def _run_chain(sampler, silent):
    """Run sampler.specs.n_draws iterations, storing every n_thin-th post-burn state"""
    t0 = time.time()
    specs = sampler.specs
    state = sampler.state
    state.set_phase(specs)
    sampler.clear_saved()

    # Run MCMC
    for it in range(specs.n_draws):
        if it == (specs.n_adapt):
            if specs.n_burn > 0:
                state.phase = 'burn'
            else:
                state.phase = 'post-burn'
            # The adapt phase skips get_inv_chol, so the current qf_info may
            # not have it yet; sampleCoefs needs it from here on
            state.qf_info.get_inv_chol()

        if it == (specs.n_pre):
            state.phase = 'post-burn'

        # Update the state
        state.update(sampler.data, sampler.prior, specs)

        if state.phase == 'post-burn' and ((it-specs.n_burn) % specs.n_thin == 0):
            # Write to samples
            sampler.save()

        if not silent and it % 500 == 0:
            print('\rBayesPPR MCMC {:.1%} Complete'.format(it / specs.n_draws), end='')

    t1 = time.time()
    if not silent:
        print('\rBayesPPR MCMC Complete. Time: {:f} seconds.'.format(t1 - t0))
    return


def bppr_resume(model, y=None, n_post=1000, n_burn=0, n_adapt=0, n_thin=1, silent=True, append=False):
    """Continue a BayesPPR chain from where model left off, optionally with a new response y.

    If the model was fitted with keep_sampler=True, its live chain (model.sampler) is continued
    directly, with its adapted proposal weights; the returned model carries the same sampler, so
    this also advances the sampler seen by model. Otherwise the chain is rebuilt from the last draw.
    With append=True the new draws are appended to those of model."""
    old_specs = model.specs
    specs = bpprSpecs(n_post, n_burn, n_adapt, n_thin, model.w_n_act, model.w_feat,
                      old_specs.adapt_act_feat, None)
    specs.proj_dir_prop_prec = old_specs.proj_dir_prop_prec
    for name in ('p_local', 'local_width', 'p_feat', 'feat_sd'):
        setattr(specs, name, getattr(old_specs, name))
    if model.sampler is not None:
        sampler = model.sampler
        specs.calibrate(sampler.data, sampler.prior)
        sampler.specs = specs
        if y is not None:
            sampler.set_y(y)
    else:
        data = bpprData(model.data.X, model.data.y if y is None else y)
        prior = copy.copy(model.prior)
        data.summarize(prior)
        specs.calibrate(data, prior)
        state = bpprState(data, prior, specs)
        state.load_draw(data, prior, model.samples.draw(model.specs.n_keep - 1), model.w_n_act, model.w_feat)
        sampler = bpprSampler(data, prior, specs, state)
    _run_chain(sampler, silent)
    new = sampler.to_model()
    if model.sampler is not None:
        new.sampler = sampler
    if append:
        new = _append_models(model, new)
    return new


def _append_models(old, new):
    """new with the draws of old prepended"""
    s_old, s_new = old.samples, new.samples
    for f in ['n_ridge', 'n_act', 'feat', 'proj_dir', 'knots', 'coefs', 's2', 'var_coefs', 'basis_mn']:
        a, b = getattr(s_old, f, None), getattr(s_new, f, None)
        if a is not None and b is not None:
            setattr(s_new, f, np.concatenate([a, b], axis=0))
    s_new.ridge_type = list(s_old.ridge_type) + list(s_new.ridge_type)
    new.specs.n_keep = old.specs.n_keep + new.specs.n_keep
    return new
