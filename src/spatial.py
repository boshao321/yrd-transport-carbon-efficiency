"""Spatial panel estimators (maximum likelihood, direct approach; Elhorst 2014, ch. 3).

Data are stacked time-major: observation t*N + i, with i in the row order of W.
effects: "two" (city and year fixed effects), "ind", "time" or "none".
"""
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from scipy import stats


# ---------------------------------------------------------------- helpers
def within(a, N, T, effects="two"):
    a = np.asarray(a, float)
    if a.ndim == 2:
        return np.column_stack([within(a[:, k], N, T, effects) for k in range(a.shape[1])])
    A = a.reshape(T, N)
    if effects == "two":
        A = A - A.mean(0, keepdims=True) - A.mean(1, keepdims=True) + A.mean()
    elif effects == "ind":
        A = A - A.mean(0, keepdims=True)
    elif effects == "time":
        A = A - A.mean(1, keepdims=True)
    return A.ravel()


def lag(W, a, T):
    """(I_T kron W) a"""
    a = np.asarray(a, float)
    N = W.shape[0]
    if a.ndim == 1:
        return (a.reshape(T, N) @ W.T).ravel()
    return np.column_stack([lag(W, a[:, k], T) for k in range(a.shape[1])])


def _bounds(W):
    ev = np.linalg.eigvals(W).real
    return ev, 1.0 / ev.min() + 1e-7, 1.0 / ev.max() - 1e-7


# ---------------------------------------------------------------- lag models (SAR / SDM)
def fit_lag(y, X, W, N, T, durbin=True, effects="two", names=None):
    Z = np.column_stack([X, lag(W, X, T)]) if durbin else np.asarray(X, float)
    Wy = lag(W, y, T)
    yt, Wyt, Zt = within(y, N, T, effects), within(Wy, N, T, effects), within(Z, N, T, effects)
    if effects == "none":
        Zt = np.column_stack([np.ones(len(yt)), Zt])
    ev, lo, hi = _bounds(W)
    NT = N * T
    ZtZ_inv_Zt = np.linalg.pinv(Zt)

    def nll(r):
        b = ZtZ_inv_Zt @ (yt - r * Wyt)
        e = yt - r * Wyt - Zt @ b
        return NT / 2 * np.log(e @ e / NT) - T * np.sum(np.log(1 - r * ev))

    rho = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}).x
    b = ZtZ_inv_Zt @ (yt - rho * Wyt)
    e = yt - rho * Wyt - Zt @ b
    s2 = e @ e / NT
    ll = -NT / 2 * np.log(2 * np.pi * s2) + T * np.sum(np.log(1 - rho * ev)) - NT / 2
    # analytical information matrix (Elhorst 2014, eq. 3.21)
    A = W @ np.linalg.inv(np.eye(N) - rho * W)
    AZb = lag(A, Zt @ b, T)
    k = Zt.shape[1]
    I = np.zeros((k + 2, k + 2))
    I[:k, :k] = Zt.T @ Zt / s2
    I[:k, k] = I[k, :k] = Zt.T @ AZb / s2
    I[k, k] = T * np.trace(A @ A + A.T @ A) + AZb @ AZb / s2
    I[k, k + 1] = I[k + 1, k] = T * np.trace(A) / s2
    I[k + 1, k + 1] = NT / (2 * s2 ** 2)
    V = np.linalg.inv(I)
    coef = np.r_[b, rho, s2]
    fitted = yt - e
    nx = np.asarray(X).shape[1]
    lab = list(names) if names is not None else [f"x{j}" for j in range(nx)]
    lab = (["const"] if effects == "none" else []) + lab + (["W*" + l for l in lab] if durbin else [])
    return dict(model="SDM" if durbin else "SAR", coef=coef, V=V, se=np.sqrt(np.diag(V)),
                names=lab + ["rho", "sigma2"], rho=rho, s2=s2, ll=ll, nx=nx, durbin=durbin,
                const=effects == "none", n=NT, r2=np.corrcoef(yt, fitted)[0, 1] ** 2, b=b)


# ---------------------------------------------------------------- error model (SEM)
def fit_err(y, X, W, N, T, effects="two", names=None):
    yt, Xt = within(y, N, T, effects), within(X, N, T, effects)
    Wyt, WXt = lag(W, yt, T), lag(W, Xt, T)
    ev, lo, hi = _bounds(W)
    NT = N * T

    def parts(l):
        ys, Xs = yt - l * Wyt, Xt - l * WXt
        b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        e = ys - Xs @ b
        return b, e, Xs

    def nll(l):
        _, e, _ = parts(l)
        return NT / 2 * np.log(e @ e / NT) - T * np.sum(np.log(1 - l * ev))

    lam = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}).x
    b, e, Xs = parts(lam)
    s2 = e @ e / NT
    ll = -NT / 2 * np.log(2 * np.pi * s2) + T * np.sum(np.log(1 - lam * ev)) - NT / 2
    B = W @ np.linalg.inv(np.eye(N) - lam * W)
    k = Xs.shape[1]
    I = np.zeros((k + 2, k + 2))
    I[:k, :k] = Xs.T @ Xs / s2
    I[k, k] = T * np.trace(B @ B + B.T @ B)
    I[k, k + 1] = I[k + 1, k] = T * np.trace(B) / s2
    I[k + 1, k + 1] = NT / (2 * s2 ** 2)
    V = np.linalg.inv(I)
    lab = list(names) if names is not None else [f"x{j}" for j in range(k)]
    return dict(model="SEM", coef=np.r_[b, lam, s2], V=V, se=np.sqrt(np.diag(V)),
                names=lab + ["lambda", "sigma2"], lam=lam, s2=s2, ll=ll, n=NT)


# ---------------------------------------------------------------- random-effects SDM (for Hausman)
def fit_lag_re(y, X, W, N, T, D=None, durbin=True):
    """City random effects (Elhorst 2014, sec. 3.3); D = extra regressors such as year dummies."""
    Z = np.column_stack([X, lag(W, X, T)]) if durbin else np.asarray(X, float)
    Z = np.column_stack([np.ones(len(y)), Z] + ([D] if D is not None else []))
    Wy = lag(W, y, T)
    ev, lo, hi = _bounds(W)
    NT = N * T

    def qd(a, phi):
        a = np.asarray(a, float)
        if a.ndim == 2:
            return np.column_stack([qd(a[:, k], phi) for k in range(a.shape[1])])
        Am = a.reshape(T, N)
        return (Am - (1 - phi) * Am.mean(0, keepdims=True)).ravel()

    def solve(r, phi):
        ys, Wys, Zs = qd(y, phi), qd(Wy, phi), qd(Z, phi)
        b = np.linalg.lstsq(Zs, ys - r * Wys, rcond=None)[0]
        e = ys - r * Wys - Zs @ b
        return b, e, Zs, ys, Wys

    def nll(p):
        r = lo + (hi - lo) / (1 + np.exp(-p[0])); phi = 1 / (1 + np.exp(-p[1]))
        _, e, *_ = solve(r, phi)
        s2 = e @ e / NT
        return NT / 2 * np.log(s2) - T * np.sum(np.log(1 - r * ev)) - N / 2 * np.log(phi ** 2)

    best = None
    for p0 in [(0.0, -2.0), (0.0, 0.0), (0.0, 2.0), (1.0, 0.0), (-1.0, 0.0)]:
        res = minimize(nll, p0, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
        if best is None or res.fun < best.fun:
            best = res
    rho = lo + (hi - lo) / (1 + np.exp(-best.x[0])); phi = 1 / (1 + np.exp(-best.x[1]))
    b, e, Zs, ys, Wys = solve(rho, phi)
    s2 = e @ e / NT
    A = W @ np.linalg.inv(np.eye(N) - rho * W)
    AZb = lag(A, Zs @ b, T)
    k = Zs.shape[1]
    I = np.zeros((k + 2, k + 2))
    I[:k, :k] = Zs.T @ Zs / s2
    I[:k, k] = I[k, :k] = Zs.T @ AZb / s2
    I[k, k] = T * np.trace(A @ A + A.T @ A) + AZb @ AZb / s2
    I[k, k + 1] = I[k + 1, k] = T * np.trace(A) / s2
    I[k + 1, k + 1] = NT / (2 * s2 ** 2)
    V = np.linalg.inv(I)
    return dict(coef=np.r_[b, rho, s2], V=V, phi=phi, rho=rho)


def hausman(fe, re, nx, durbin=True):
    """Compare slope coefficients on X (and WX) between FE and RE lag models."""
    kq = nx * (2 if durbin else 1)
    bf, Vf = fe["coef"][:kq], fe["V"][:kq, :kq]
    br, Vr = re["coef"][1:1 + kq], re["V"][1:1 + kq, 1:1 + kq]
    d = bf - br
    Vd = Vf - Vr
    w, U = np.linalg.eigh((Vd + Vd.T) / 2)
    keep = w > 1e-12 * w.max()
    H = float(d @ U[:, keep] @ np.diag(1 / w[keep]) @ U[:, keep].T @ d)
    df = int(keep.sum())
    return H, df, 1 - stats.chi2.cdf(H, df)


# ---------------------------------------------------------------- effects
def effects(res, W, nsim=2000, seed=0, ci=False):
    """Direct, indirect and total effects (LeSage & Pace 2009). Point estimates are evaluated
    at the ML estimates; standard errors are the s.d. of nsim draws from N(theta, V). With
    ci=True the 2.5th and 97.5th percentiles of the draws are returned as well."""
    N = W.shape[0]; nx = res["nx"]; c0 = 1 if res["const"] else 0
    idx = list(range(c0, c0 + nx)) + (list(range(c0 + nx, c0 + 2 * nx)) if res["durbin"] else [])
    idx += [len(res["coef"]) - 2]

    def eff(th):
        rho = th[-1]; beta = th[:nx]; theta = th[nx:2 * nx] if res["durbin"] else np.zeros(nx)
        Si = np.linalg.inv(np.eye(N) - rho * W)
        out = np.empty((nx, 3))
        for j in range(nx):
            S = Si @ (beta[j] * np.eye(N) + theta[j] * W)
            d = np.trace(S) / N; t = S.sum() / N
            out[j] = d, t - d, t
        return out

    th = res["coef"][idx]; V = res["V"][np.ix_(idx, idx)]
    point = eff(th)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(th, V, size=nsim)
    sims = np.array([eff(dr) for dr in draws])
    se = sims.std(0, ddof=1)
    if ci:
        return point, se, np.percentile(sims, 2.5, axis=0), np.percentile(sims, 97.5, axis=0)
    return point, se


# ---------------------------------------------------------------- tests
def lm_tests(y, X, W, N, T, effects="two"):
    """LM and robust LM tests on the non-spatial FE model (Anselin et al. 2008; Elhorst 2014)."""
    yt, Xt = within(y, N, T, effects), within(X, N, T, effects)
    b = np.linalg.lstsq(Xt, yt, rcond=None)[0]
    e = yt - Xt @ b; NT = N * T; s2 = e @ e / NT
    Wy = within(lag(W, y, T), N, T, effects)
    We = lag(W, e, T)
    TW = np.trace(W @ W + W.T @ W)
    WXb = within(lag(W, Xt @ b, T), N, T, effects)
    M = WXb - Xt @ np.linalg.lstsq(Xt, WXb, rcond=None)[0]
    J = (WXb @ M + T * TW * s2) / s2
    g_lag = e @ Wy / s2; g_err = e @ We / s2
    out = {
        "LM-lag": g_lag ** 2 / J,
        "Robust LM-lag": (g_lag - g_err) ** 2 / (J - T * TW),
        "LM-error": g_err ** 2 / (T * TW),
        "Robust LM-error": (g_err - T * TW / J * g_lag) ** 2 / (T * TW * (1 - T * TW / J)),
    }
    return {k: (v, 1 - stats.chi2.cdf(v, 1)) for k, v in out.items()}


def moran(x, W):
    """Global Moran's I with expectation and variance under normality."""
    W = W / W.sum(1, keepdims=True); n = len(x); z = x - x.mean()
    S0 = W.sum(); S1 = 0.5 * ((W + W.T) ** 2).sum(); S2 = ((W.sum(0) + W.sum(1)) ** 2).sum()
    I = n / S0 * (z @ W @ z) / (z @ z)
    EI = -1 / (n - 1)
    VI = (n * n * S1 - n * S2 + 3 * S0 ** 2) / ((n * n - 1) * S0 ** 2) - EI ** 2
    zz = (I - EI) / np.sqrt(VI)
    return I, zz, 1 - stats.norm.cdf(zz)


def wald(theta, V, R, r):
    d = R @ theta - r
    W = float(d @ np.linalg.solve(R @ V @ R.T, d))
    return W, R.shape[0], 1 - stats.chi2.cdf(W, R.shape[0])


def wald_common_factor(res):
    """H0: theta + rho * beta = 0 (SDM reduces to SEM), delta method."""
    nx = res["nx"]; c0 = 1 if res["const"] else 0
    idx = list(range(c0, c0 + 2 * nx)) + [len(res["coef"]) - 2]
    th = res["coef"][idx]; V = res["V"][np.ix_(idx, idx)]
    beta, theta, rho = th[:nx], th[nx:2 * nx], th[-1]
    g = theta + rho * beta
    G = np.zeros((nx, 2 * nx + 1))
    G[:, :nx] = rho * np.eye(nx); G[:, nx:2 * nx] = np.eye(nx); G[:, -1] = beta
    Wst = float(g @ np.linalg.solve(G @ V @ G.T, g))
    return Wst, nx, 1 - stats.chi2.cdf(Wst, nx)
