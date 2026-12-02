"""Outlier screening for city panel series.

Spikes (isolated recording errors) are found with the Hampel identifier (Hampel, 1974;
Davies and Gather, 1993; Pearson et al., 2016) applied to the log series of each city:
an observation is flagged when its distance from the median of the neighbouring years
(half window K, the observation itself excluded) exceeds T scaled MADs. Because many
compiled series are smooth or were already interpolated, the MAD can be close to zero
(the "implosion" problem discussed by Pearson et al., 2016), so a flag also requires the
value to be at least FLOOR times, or at most 1/FLOOR times, that local median.
Flagged values are set to missing and filled by linear interpolation of the log series
within the city. Only interior years are screened: at the first and last year a spike cannot be
told apart from a level shift, so jumps there are left to the level break rule below.

Common breaks are changes in statistical coverage that hit all cities in the same year. A year
is a common break when the cross-city median growth in that year differs from the median of the
cross-city median growth in the other years by a factor of at least COMMON. Every city's series
is then ratio-spliced at that year in the same way as an individual level break.

Level breaks (a jump of at least BREAK that persists in the following two years, or that occurs
in the last year, where persistence cannot be observed) are not treated as errors. They are
removed by ratio splicing: the segment before the break is rescaled so that the change at the
break equals the city's median growth rate in other years, which puts the whole series on the
basis of the latest (revised) statistics.
"""
import numpy as np, pandas as pd

K, T, FLOOR = 2, 3.0, 2.0
BREAK = 1.75
COMMON = 1.25


def hampel(x, k=K, t=T, floor=FLOOR):
    lx = np.log(np.asarray(x, float)); n = len(lx)
    flag = np.zeros(n, bool); ratio = np.ones(n)
    for i in range(1, n - 1):                    # interior years only
        w = np.r_[lx[max(0, i - k):i], lx[i + 1:min(n, i + k + 1)]]
        med = np.median(w); mad = 1.4826 * np.median(np.abs(w - med))
        dev = lx[i] - med
        ratio[i] = np.exp(dev)
        flag[i] = abs(dev) > t * mad and abs(dev) >= np.log(floor)
    return flag, ratio


def fill_log(s):
    """Linear interpolation of log values inside the series; nearest value at the ends."""
    l = np.log(s.astype(float))
    l = l.interpolate(limit_area="inside").ffill().bfill()
    return np.exp(l)


def clean_spikes(df, var, verified=None, by="city", time="year"):
    """Return cleaned series and a list of [city, year, old, new, ratio] for replaced values.
    verified: boolean Series; observations confirmed by an independent source are never replaced."""
    df = df.sort_values([by, time])
    out = df[var].astype(float).copy(); log = []
    for c, g in df.groupby(by):
        flag, ratio = hampel(g[var].to_numpy(float))
        if verified is not None:
            flag &= ~verified.loc[g.index].to_numpy(bool)
        if flag.any():
            s = g[var].astype(float).copy(); s[flag] = np.nan
            new = fill_log(s)
            for idx, f, r in zip(g.index, flag, ratio):
                if f:
                    log.append([c, int(df.loc[idx, time]), float(df.loc[idx, var]), float(new[idx]), round(float(r), 2)])
            out.loc[g.index] = new
    return out, log


def splice_breaks(df, var, by="city", time="year", thr=BREAK):
    """Ratio-splice persistent level breaks (|one-year change| >= thr and the next two years stay
    on the new level). Returns spliced series and a log of breaks."""
    df = df.sort_values([by, time]); out = df[var].astype(float).copy(); log = []
    for c, g in df.groupby(by):
        lx = np.log(g[var].to_numpy(float)); n = len(lx)
        d = np.diff(lx)
        breaks = []
        for i in range(1, n):
            post = lx[i:min(n, i + 3)]
            if abs(d[i - 1]) >= np.log(thr) and np.all(np.sign(post - lx[i - 1]) == np.sign(d[i - 1])) \
                    and np.all(np.abs(post - lx[i - 1]) >= np.log(thr) * 0.8):
                breaks.append(i)
        if not breaks:
            continue
        normal = np.delete(d, [b - 1 for b in breaks])
        g_med = np.median(normal) if len(normal) else 0.0
        adj = lx.copy()
        for b in sorted(breaks, reverse=True):
            shift = (adj[b] - adj[b - 1]) - g_med
            adj[:b] += shift
            log.append([c, int(g[time].iloc[b]), round(float(np.exp(d[b - 1])), 2)])
        out.loc[g.index] = np.exp(adj)
    return out, log


def _splice_at(lx, breaks):
    """Rescale the segment before each break so the change at the break equals the median
    growth of the series in the other years."""
    d = np.diff(lx)
    normal = np.delete(d, [b - 1 for b in breaks])
    g_med = np.median(normal) if len(normal) else 0.0
    adj = lx.copy()
    for b in sorted(breaks, reverse=True):
        adj[:b] += (adj[b] - adj[b - 1]) - g_med
    return adj


def common_breaks(df, var, by="city", time="year", thr=COMMON):
    """Detect years in which the cross-city median growth departs from its usual value by a
    factor of at least thr and ratio-splice every city at those years.
    Returns the spliced series and a list of [year, median growth in that year, usual median]."""
    pv = np.log(df.pivot(index=by, columns=time, values=var).sort_index(axis=1))
    med = pv.diff(axis=1).iloc[:, 1:].median()
    log = []
    years = list(pv.columns)
    for t_, m in med.items():
        usual = np.median(med.drop(t_))
        if abs(m - usual) >= np.log(thr):
            log.append([int(t_), round(float(np.exp(m)), 3), round(float(np.exp(usual)), 3)])
    out = df[var].astype(float).copy()
    if not log:
        return out, log
    bidx = [years.index(t_) for t_, _, _ in log]
    for c, row in pv.iterrows():
        adj = np.exp(_splice_at(row.to_numpy(float), bidx))
        for t_, v in zip(years, adj):
            out[(df[by] == c) & (df[time] == t_)] = v
    return out, log
