"""Two-stage network SBM with an undesirable output (Tone and Tsutsui, 2009) and its
super-efficiency version (Tone, 2002). Non-oriented, constant returns to scale
(rts="vrs" adds the convexity constraint sum lam_k = 1 in each stage, used as a robustness check).

Stage 1 (transport service): inputs L, K, H, E -> links Z (freight turnover, postal volume,
freight volume) and the undesirable output C (CO2).
Stage 2 (value creation): inputs L, K, links Z -> desirable output Y (value added).
L and K are shared by both stages. Because SBM is units invariant, any constant split
a:(1-a) of L and K gives identical scores, so no split is applied.

Link treatment (argument `link`):
  "output" : links are desirable outputs of stage 1. Stage 1 must deliver at least the observed
             services (z_o = Z lam1 - s_z), the shortfall slacks s_z enter the stage 1 output term
             together with the CO2 slack, and stage 2 uses the projected links (Z lam1 = Z lam2).
  "fixed"  : links are held at their observed values in both stages (Z lam1 = Z lam2 = z_o).
  "free"   : links are discretionary, only continuity Z lam1 = Z lam2 is imposed.

Regular model (rho <= 1), stage k:
  rho_k = [1 - mean_i(s_ki^- / x_ki)] / [1 + mean_r(s_kr^+ / y_kr)]
  overall rho = sum_k w_k [1 - mean(s^-/x)] / sum_k w_k [1 + mean(s^+/y)]
Super-efficiency model (DMU o removed from the reference set, used when rho = 1):
  projected inputs x_bar = x_o + s^- >= X lam, projected bad outputs b_bar = b_o + s^b >= B lam,
  projected good outputs y_bar = y_o - s^+ <= Y lam (0 <= s^+ <= y_o), and
  overall = sum_k w_k [1 + mean(s^-/x)] / sum_k w_k [1 - mean(s^+/y)] >= 1.
  It is used only to rank frontier units (TCEE_super); all analyses use the regular scores. Stage scores always come from the regular model, so
  they are bounded by one (and equal one for frontier DMUs). tests/check_stage_uniqueness.py
  verifies that the stage scores are unique on the optimal face of every regular program.
"""
import numpy as np
from scipy.optimize import linprog

IN1 = ["L", "K", "H", "E"]
LINKS = ["Z1", "Z2", "Z3"]
IN2 = ["L", "K"]
SPEC = dict(in1=IN1, links=LINKS, in2=IN2)      # alternative structures pass their own lists


def _build(ref, o, w, super_, link, spec=None, rts="crs"):
    sp = SPEC if spec is None else {**SPEC, **spec}
    IN1, LINKS, IN2 = sp["in1"], sp["links"], sp["in2"]
    if super_:
        ref = ref[~((ref["city"] == o["city"]) & (ref["year"] == o["year"]))]
    # Every variable is divided by the value of DMU o. The SBM is units invariant, so the scores are
    # unchanged, but all coefficients of the scaled LP are of order one. Without this scaling the
    # denominator coefficient w1/(q1 z_o) of freight turnover falls below 1e-9 for the largest
    # cities and HiGHS drops it as a tiny matrix entry.
    cols = list(dict.fromkeys(IN1 + LINKS + IN2 + ["C", "Y"]))
    sc = {k: (float(o[k]) if float(o[k]) > 0 else float(ref[k].mean())) for k in cols}
    ref = ref.assign(**{k: ref[k].to_numpy(float) / sc[k] for k in cols})
    o = o.copy()
    for k in cols:
        o[k] = float(o[k]) / sc[k]
    n = len(ref)
    X1 = ref[IN1].to_numpy(float).T; x1 = o[IN1].to_numpy(float)
    B = ref["C"].to_numpy(float); b = float(o["C"])
    Z = ref[LINKS].to_numpy(float).T; z = o[LINKS].to_numpy(float)
    X2 = ref[IN2].to_numpy(float).T; x2 = o[IN2].to_numpy(float)
    Y = ref["Y"].to_numpy(float); y = float(o["Y"])
    m1, m2, q = len(IN1), len(IN2), len(LINKS)
    nz = q if link == "output" else 0
    q1 = 1 + nz                                   # number of stage 1 outputs in the SBM output term
    # variable layout: t | lam1 | lam2 | s1 | sb | sz | s2 | sy
    it = 0; l1 = slice(1, 1 + n); l2 = slice(1 + n, 1 + 2 * n)
    s1 = slice(1 + 2 * n, 1 + 2 * n + m1); sb = s1.stop
    sz = slice(sb + 1, sb + 1 + nz); s2 = slice(sz.stop, sz.stop + m2); sy = s2.stop
    nv = sy + 1
    sg = -1.0 if super_ else 1.0
    c = np.zeros(nv); c[it] = 1.0
    c[s1] = -sg * w[0] / m1 / x1
    if m2:
        c[s2] = -sg * w[1] / m2 / x2
    den = np.zeros(nv); den[it] = 1.0
    den[sb] = sg * w[0] / q1 / b; den[sy] = sg * w[1] / y
    if nz:
        den[sz] = sg * w[0] / q1 / z
    Aeq, beq, Aub, bub = [den], [1.0], [], []
    row = lambda: np.zeros(nv)
    if not super_:
        for i in range(m1):
            r = row(); r[it] = x1[i]; r[l1] = -X1[i]; r[s1.start + i] = -1; Aeq.append(r); beq.append(0.0)
        r = row(); r[it] = b; r[l1] = -B; r[sb] = -1; Aeq.append(r); beq.append(0.0)
        for i in range(m2):
            r = row(); r[it] = x2[i]; r[l2] = -X2[i]; r[s2.start + i] = -1; Aeq.append(r); beq.append(0.0)
        r = row(); r[it] = y; r[l2] = -Y; r[sy] = 1; Aeq.append(r); beq.append(0.0)
        if link == "output":                      # t z_o = Z lam1 - s_z
            for k in range(q):
                r = row(); r[it] = z[k]; r[l1] = -Z[k]; r[sz.start + k] = 1; Aeq.append(r); beq.append(0.0)
    else:
        for i in range(m1):
            r = row(); r[l1] = X1[i]; r[it] = -x1[i]; r[s1.start + i] = -1; Aub.append(r); bub.append(0.0)
        r = row(); r[l1] = B; r[it] = -b; r[sb] = -1; Aub.append(r); bub.append(0.0)
        for i in range(m2):
            r = row(); r[l2] = X2[i]; r[it] = -x2[i]; r[s2.start + i] = -1; Aub.append(r); bub.append(0.0)
        r = row(); r[l2] = -Y; r[it] = y; r[sy] = -1; Aub.append(r); bub.append(0.0)
        r = row(); r[it] = -y; r[sy] = 1; Aub.append(r); bub.append(0.0)
        if link == "output":                      # z_o - s_z <= Z lam1, s_z <= z_o
            for k in range(q):
                r = row(); r[l1] = -Z[k]; r[it] = z[k]; r[sz.start + k] = -1; Aub.append(r); bub.append(0.0)
                r = row(); r[it] = -z[k]; r[sz.start + k] = 1; Aub.append(r); bub.append(0.0)
    if rts == "vrs":                              # convexity of each stage: sum lam_k = 1 (scaled: = t)
        for sl in (l1, l2):
            r = row(); r[sl] = 1.0
            if super_:
                Aeq.append(r); beq.append(1.0)
            else:
                r[it] = -1.0; Aeq.append(r); beq.append(0.0)
    if link == "fixed":
        for k in range(q):
            r = row(); r[l1] = Z[k]; r[it] = -z[k]; Aeq.append(r); beq.append(0.0)
            r = row(); r[l2] = Z[k]; r[it] = -z[k]; Aeq.append(r); beq.append(0.0)
    else:                                         # continuity between stages
        for k in range(q):
            r = row(); r[l1] = Z[k]; r[l2] = -Z[k]; Aeq.append(r); beq.append(0.0)
    A_ub = np.array(Aub) if Aub else None
    b_ub = np.array(bub) if bub else None
    bounds = [(1e-12, None)] + [(0, None)] * (nv - 1)
    parts = dict(it=it, s1=s1, sb=sb, sz=sz, s2=s2, sy=sy, x1=x1, b=b, z=z, x2=x2, y=y,
                 m1=m1, m2=m2, q1=q1, sg=sg, bs=sc["C"])
    return c, A_ub, b_ub, np.array(Aeq), np.array(beq), bounds, parts


def _stage_terms(v, P):
    """Numerators and denominators of the two stage scores from a (scaled) LP solution."""
    t, sg = v[P["it"]], P["sg"]
    n1 = 1 - sg * np.mean(v[P["s1"]] / t / P["x1"])
    sz = np.sum(v[P["sz"]] / t / P["z"]) if P["q1"] > 1 else 0.0
    d1 = 1 + sg * (v[P["sb"]] / t / P["b"] + sz) / P["q1"]
    n2 = 1 - sg * np.mean(v[P["s2"]] / t / P["x2"]) if P["m2"] else 1.0
    d2 = 1 + sg * v[P["sy"]] / t / P["y"]
    return n1, d1, n2, d2


def _solve(ref, o, w, super_, link, spec=None, rts="crs"):
    c, A_ub, b_ub, A_eq, b_eq, bounds, P = _build(ref, o, w, super_, link, spec, rts)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    for m_, opt_ in [("highs-ipm", {}), ("highs-ds", {"presolve": False})]:   # rare numerical failures
        if res.status == 0:
            break
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method=m_, options=opt_)
    if res.status != 0:
        return (np.nan, np.nan, np.nan, np.nan)
    n1, d1, n2, d2 = _stage_terms(res.x, P)
    overall = (w[0] * n1 + w[1] * n2) / (w[0] * d1 + w[1] * d2)
    co2_slack = res.x[P["sb"]] / res.x[P["it"]] * P["bs"]   # excess CO2 in original units (regular model)
    return (overall, n1 / d1, n2 / d2, co2_slack)


def stage_range(ref, o, w=(0.5, 0.5), link="output", tol=1e-12):
    """Uniqueness check for the stage scores. On the optimal face of the overall program, the
    stage score num/den (both linear in the scaled variables, den > 0) is constant if and only
    if num - r0*den is identically zero, where r0 is the score at one optimal solution.
    Returns (r0_1, max|num-r0 den|_1, r0_2, max|...|_2)."""
    c, A_ub, b_ub, A_eq, b_eq, bounds, P = _build(ref, o, w, False, link)
    sol = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    cap = sol.fun + tol * max(1.0, abs(sol.fun))
    A_f = c[None, :] if A_ub is None else np.vstack([A_ub, c])
    b_f = np.array([cap]) if b_ub is None else np.r_[b_ub, cap]
    t, sg = P["it"], P["sg"]
    out = []
    for k in (1, 2):
        num = np.zeros(len(c)); dnm = np.zeros(len(c)); num[t] = 1; dnm[t] = 1
        if k == 1:
            num[P["s1"]] = -sg / P["m1"] / P["x1"]
            dnm[P["sb"]] = sg / P["q1"] / P["b"]
            if P["q1"] > 1:
                dnm[P["sz"]] = sg / P["q1"] / P["z"]
        else:
            num[P["s2"]] = -sg / P["m2"] / P["x2"]; dnm[P["sy"]] = sg / P["y"]
        r0 = (num @ sol.x) / (dnm @ sol.x)
        g = num - r0 * dnm
        lo = linprog(g, A_ub=A_f, b_ub=b_f, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        hi = linprog(-g, A_ub=A_f, b_ub=b_f, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        dev = max(abs(lo.fun), abs(hi.fun)) / (dnm @ sol.x)
        out += [r0, dev]
    return tuple(out)


def co2_slack_range(ref, o, w=(0.5, 0.5), link="output", tol=1e-9):
    """Smallest and largest CO2 slack (original units) over the near optimal set of the regular
    program, the feasible solutions whose objective is at most rho* (1 + tol). With u = v / t,
    the set {c.v <= rho* (1 + tol), constraints} becomes the LP
    {u[t] = 1, den.u = tau, homogeneous rows of A_eq u = 0, c.u <= rho* tau, u, tau >= 0},
    and u[sb] is the CO2 slack, so its bounds are two linear programs."""
    c, A_ub, b_ub, A_eq, b_eq, bounds, P = _build(ref, o, w, False, link)
    sol = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    cap = sol.fun * (1 + tol) + 1e-12
    nv = len(c)
    Ae = np.zeros((A_eq.shape[0] + 1, nv + 1)); be = np.zeros(A_eq.shape[0] + 1)
    Ae[:-1, :nv] = A_eq; Ae[0, nv] = -1.0
    Ae[-1, P["it"]] = 1.0; be[-1] = 1.0
    Au = np.zeros((1, nv + 1)); Au[0, :nv] = c; Au[0, nv] = -cap
    f = np.zeros(nv + 1); f[P["sb"]] = 1.0
    kw = dict(A_ub=Au, b_ub=[0.0], A_eq=Ae, b_eq=be, bounds=[(0, None)] * (nv + 1), method="highs")
    lo, hi = linprog(f, **kw), linprog(-f, **kw)
    return sol.x[P["sb"]] / sol.x[P["it"]] * P["bs"], lo.fun * P["bs"], -hi.fun * P["bs"]


def score(ref, o, w=(0.5, 0.5), link="output", super_eff=False, spec=None, rts="crs"):
    """Return (overall, service stage, value stage, CO2 slack) of DMU o against ref from the
    regular network SBM; all scores are bounded by one. With super_eff=True the overall score of
    frontier DMUs (score 1) is replaced by the super-efficiency score, used only for ranking."""
    r = _solve(ref, o, w, False, link, spec, rts)
    if super_eff and r[0] >= 1 - 1e-8:
        r2 = _solve(ref, o, w, True, link, spec, rts)
        if not np.isnan(r2[0]):
            return (r2[0], r[1], r[2], r[3])
    return r


def evaluate(df, frontier="global", w=(0.5, 0.5), link="output", super_eff=False, spec=None, rts="crs"):
    """Columns: overall, service stage, value stage, CO2 slack.
    frontier='global': all years pooled (scores comparable across years);
    frontier='contemporaneous': one frontier per year."""
    out = []
    for _, o in df.iterrows():
        ref = df if frontier == "global" else df[df["year"] == o["year"]]
        out.append(score(ref, o, w, link, super_eff, spec, rts))
    return np.array(out)
