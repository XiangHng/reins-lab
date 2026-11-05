"""Occurrence-based treaty economics; fictional currency millions, NOT SCR.
One row is one occurrence's total ultimate loss. Contract order: XL -> aggregate
-> QS of remainder. Base indications remain fixed across stress scenarios.
"""
from dataclasses import dataclass
import numpy as np

PAT = np.array([.45, .30, .15, .10])
VERSION = "2.0.0"


def _finite(**items):
    for key, value in items.items():
        if not np.isfinite(value):
            raise ValueError(f"{key} must be finite")


@dataclass(frozen=True)
class Portfolio:
    freq: str = "nb"
    lam: float = 50
    disp: float = .15
    sev: str = "ln"
    mu: float = -.8
    sig: float = 1.5
    xm: float = .75
    alp: float = 2.2
    gwp: float = 100
    trend: float = 1.5
    seed: int = 42
    n: int = 50_000
    cap: float = 300

    def __post_init__(self):
        _finite(lam=self.lam, disp=self.disp, mu=self.mu, sig=self.sig,
                xm=self.xm, alp=self.alp, gwp=self.gwp, trend=self.trend, cap=self.cap)
        if self.freq not in {"nb", "po"} or self.sev not in {"ln", "pa"}:
            raise ValueError("frequency must be nb/po; severity must be ln/pa")
        if self.lam < 0 or self.disp < 0 or self.sig < 0 or self.xm <= 0 or self.alp <= 0:
            raise ValueError("invalid frequency/severity parameters")
        if self.gwp <= 0 or self.trend < 0 or self.cap < self.xm:
            raise ValueError("invalid GWP, trend or Pareto cap")
        if not isinstance(self.n, (int, np.integer)) or not 2 <= self.n <= 1_000_000:
            raise ValueError("n must be an integer in [2, 1000000]")
        if not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.lam * self.n > 30_000_000:
            raise ValueError("requested expected event count exceeds memory guard")


@dataclass(frozen=True)
class Scenario:
    name: str
    infl: float
    level: float
    slope: float
    freq_scale: float = 1
    severity_scale: float = 1
    recovery_haircut: float = 0
    payment_delay: float = 0

    def __post_init__(self):
        _finite(infl=self.infl, level=self.level, slope=self.slope,
                freq_scale=self.freq_scale, severity_scale=self.severity_scale,
                recovery_haircut=self.recovery_haircut, payment_delay=self.payment_delay)
        if self.infl <= -100 or self.freq_scale < 0 or self.severity_scale < 0:
            raise ValueError("invalid inflation or loss scale")
        if not 0 <= self.recovery_haircut <= 1 or self.payment_delay < 0:
            raise ValueError("invalid recovery haircut/delay")
        if not self.name:
            raise ValueError("scenario requires a name")


@dataclass(frozen=True)
class Treaty:
    name: str
    qs: float = 0
    ret: float = 5
    lim: float = 15
    rn: int = 1
    ar: float = 0
    al: float = 0

    def __post_init__(self):
        _finite(qs=self.qs, ret=self.ret, lim=self.lim, ar=self.ar, al=self.al)
        if not 0 <= self.qs <= 100 or min(self.ret, self.lim, self.ar, self.al) < 0:
            raise ValueError("QS must be 0..100; attachments/limits non-negative")
        if not isinstance(self.rn, (int, np.integer)) or not 0 <= self.rn <= 10:
            raise ValueError("reinstatements must be an integer in [0, 10]")
        if not self.name:
            raise ValueError("treaty requires a name")


@dataclass(frozen=True)
class Pricing:
    xl_sd_load: float = .20
    aggregate_sd_load: float = .25
    expense_margin: float = .05
    commission: float = .25
    reinstatement_rate: float = 1

    def __post_init__(self):
        _finite(**self.__dict__)
        if min(self.xl_sd_load, self.aggregate_sd_load, self.expense_margin,
               self.reinstatement_rate) < 0 or not 0 <= self.commission <= 1:
            raise ValueError("invalid pricing assumptions")


@dataclass(frozen=True)
class Quote:
    treaty: Treaty
    xl_upfront: float
    aggregate: float
    qs_gross: float
    commission: float
    reinstatement_rate: float

    def __post_init__(self):
        _finite(xl_upfront=self.xl_upfront, aggregate=self.aggregate,
                qs_gross=self.qs_gross, commission=self.commission,
                reinstatement_rate=self.reinstatement_rate)
        if min(self.xl_upfront, self.aggregate, self.qs_gross, self.commission,
               self.reinstatement_rate) < 0 or self.commission > self.qs_gross:
            raise ValueError("invalid quote cash flows")


SCEN = [Scenario("Base", 3, 4, 1), Scenario("Inflation shock", 7, 4.5, .5),
        Scenario("Rate shock", 3, 6, -.5), Scenario("Stagflation", 8, 5.5, -1),
        Scenario("Loss frequency +20%", 3, 4, 1, freq_scale=1.2),
        Scenario("Recovery stress", 3, 4, 1, recovery_haircut=.10, payment_delay=1)]
TREATIES = [Treaty("None", lim=0, rn=0), Treaty("A", ret=5, lim=15, rn=1),
            Treaty("B", ret=3, lim=10, rn=2, ar=85, al=25),
            Treaty("C", qs=25, ret=8, lim=12, rn=1),
            Treaty("QS only", qs=25, lim=0, rn=0)]


def ns(t, s):
    """Continuous zero yields: tau=2, curvature=1pp; defined at t=0."""
    t = np.asarray(t, dtype=float)
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError("maturities must be finite/non-negative")
    x = t / 2
    f = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
    return (s.level - s.slope * f + f - np.exp(-x)) / 100


def discount(t, sc):
    t = np.asarray(t, dtype=float)
    return np.exp(-ns(t, sc) * t)


def payout_pattern(pattern=PAT):
    pattern = np.asarray(pattern, dtype=float)
    if pattern.ndim != 1 or not pattern.size or np.any(~np.isfinite(pattern)):
        raise ValueError("payout pattern must be a nonempty finite vector")
    if np.any(pattern < 0) or not np.isclose(pattern.sum(), 1):
        raise ValueError("payout shares must be nonnegative and sum to 1")
    return pattern


def pv_factor(sc, pattern=PAT, delay=0):
    pattern = payout_pattern(pattern)
    if not np.isfinite(delay) or delay < 0:
        raise ValueError("delay must be finite/nonnegative")
    return float(pattern @ discount(np.arange(1, len(pattern) + 1) + delay, sc))


def simulate(p=Portfolio(), lam_scale=1):
    """Seeded occurrence frequency/severity. CRN across structures/macros using
    identical claims. Frequency stresses are NOT paired CRN: counts and event
    year mapping change. Their sensitivities retain Monte Carlo noise.
    """
    if not np.isfinite(lam_scale) or lam_scale < 0:
        raise ValueError("frequency multiplier must be finite/nonnegative")
    count_rng, severity_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(p.seed).spawn(2)]
    intensity = np.ones(p.n)
    if p.freq == "nb" and p.disp > 0:
        intensity = count_rng.gamma(1 / p.disp, p.disp, p.n)
    mean = p.lam * lam_scale * intensity
    if mean.sum() > 30_000_000:
        raise ValueError("expected event count exceeds memory guard")
    counts = count_rng.poisson(mean)
    if counts.sum() > 40_000_000:
        raise ValueError("realized event count exceeds memory guard")
    idx = np.repeat(np.arange(p.n), counts)
    sev = (severity_rng.lognormal(p.mu, p.sig, idx.size) if p.sev == "ln"
           else np.minimum(p.xm * (1 - severity_rng.random(idx.size)) ** (-1 / p.alp), p.cap))
    return idx, sev, counts


def stat(a, alpha=.99):
    a = np.asarray(a, dtype=float)
    if a.ndim != 1 or a.size < 2 or np.any(~np.isfinite(a)) or not 0 < alpha < 1:
        raise ValueError("statistics require >=2 finite values and alpha in (0,1)")
    s = np.sort(a)
    mass = (1 - alpha) * len(s)
    whole = int(np.floor(mass + 1e-10))
    fraction = max(0., mass - whole)
    total = s[-whole:].sum() if whole else 0.
    if fraction > 1e-10:
        total += fraction * s[-whole - 1]
    return dict(m=float(a.mean()), sd=float(a.std(ddof=1)),
                var=float(s[max(0, int(np.ceil(alpha * len(s))) - 1)]),
                tv=float(total / mass), s=s)


def recoveries(cl, sc, tr, p, mult=1):
    idx, sev, counts = map(np.asarray, cl)
    if counts.shape != (p.n,) or idx.ndim != 1 or sev.shape != idx.shape:
        raise ValueError("claims/count dimensions mismatch")
    if idx.dtype.kind not in "iu" or counts.dtype.kind not in "iu":
        raise ValueError("event year indices/counts must be integers")
    if np.any(idx < 0) or np.any(idx >= p.n) or np.any(counts < 0):
        raise ValueError("invalid event indices/counts")
    if not np.array_equal(np.bincount(idx, minlength=p.n), counts):
        raise ValueError("counts must reconcile to event year indices")
    if np.any(~np.isfinite(sev)) or np.any(sev < 0) or not np.isfinite(mult) or mult < 0:
        raise ValueError("severities/multiplier must be finite/nonnegative")
    c = sev * (1 + sc.infl / 100) ** p.trend * sc.severity_scale * mult
    G = np.bincount(idx, weights=c, minlength=p.n)
    X = np.minimum(np.bincount(idx, weights=np.clip(c - tr.ret, 0, tr.lim), minlength=p.n), tr.lim * (1 + tr.rn))
    remainder = G - X
    A = np.clip(remainder - tr.ar, 0, tr.al)
    Q = (remainder - A) * tr.qs / 100
    contractual = X + A + Q
    collectible = contractual * (1 - sc.recovery_haircut)
    reinstated_units = np.minimum(X, tr.lim * tr.rn) / tr.lim if tr.lim else np.zeros(p.n)
    return dict(G=G, X=X, A=A, Q=Q, C=collectible, contractual=contractual,
                N=G - collectible, reinstated_units=reinstated_units)


def quote(cl, tr, p, pricing=Pricing(), base=SCEN[0]):
    """Synthetic indication. ALL-IN XL=(1+expense)*(E[XL]+load*SD).
    Solve upfront after amount-only paid reinstatements; explicit QS commission.
    """
    r = recoveries(cl, base, tr, p)
    x, a = stat(r["X"]), stat(r["A"])
    allin = (1 + pricing.expense_margin) * (x["m"] + pricing.xl_sd_load * x["sd"]) if tr.lim else 0
    upfront = allin / (1 + pricing.reinstatement_rate * r["reinstated_units"].mean())
    agg = (1 + pricing.expense_margin) * (a["m"] + pricing.aggregate_sd_load * a["sd"]) if tr.al else 0
    gross = p.gwp * tr.qs / 100
    return Quote(tr, float(upfront), float(agg), gross, gross * pricing.commission, pricing.reinstatement_rate)


def evaluate(cl, sc, tr, p, mult=1, coc=.10, fixed_quote=None,
             pricing=Pricing(), capital_alpha=.995, pattern=PAT):
    if not np.isfinite(coc) or coc < 0 or not 0 < capital_alpha < 1:
        raise ValueError("invalid cost of capital/confidence")
    q = fixed_quote or quote(cl, tr, p, pricing)
    if q.treaty != tr:
        raise ValueError("quote must match treaty terms")
    r = recoveries(cl, sc, tr, p, mult)
    v, vc = pv_factor(sc, pattern), pv_factor(sc, pattern, sc.payment_delay)
    net_pv = r["G"] * v - r["C"] * vc
    sg, sn = stat(r["G"]), stat(r["N"])
    gp, npv = stat(r["G"] * v), stat(net_pv)
    rip = q.xl_upfront * q.reinstatement_rate * r["reinstated_units"]
    premium_by_year = q.xl_upfront + q.aggregate + q.qs_gross - q.commission + rip
    premium = float(premium_by_year.mean())
    expense_by_year = premium_by_year - r["C"] * vc
    pattern = payout_pattern(pattern)
    gt = np.arange(1, len(pattern) + 1)
    ct = gt + sc.payment_delay
    years = np.arange(int(np.ceil(ct[-1])))
    capital_g, capital_n = [], []
    for j in years:
        gf = float(np.sum(pattern[gt > j] * discount(gt[gt > j], sc)) / discount(j, sc))
        cf = float(np.sum(pattern[ct > j] * discount(ct[ct > j], sc)) / discount(j, sc))
        sr = stat(r["G"] * gf - r["C"] * cf, capital_alpha)
        gr = stat(r["G"] * gf, capital_alpha)
        capital_g.append(max(0, gr["tv"] - gr["m"]))
        capital_n.append(max(0, sr["tv"] - sr["m"]))
    capital_g, capital_n = np.array(capital_g), np.array(capital_n)
    annual_relief = capital_g - capital_n
    capital_annuity = float(annual_relief @ discount(years + 1, sc))
    exp_cost = float(expense_by_year.mean())
    net_earned = p.gwp - q.qs_gross - q.xl_upfront - q.aggregate - float(rip.mean())
    relief = float(annual_relief[0])
    delta_tail = gp["tv"] - npv["tv"]
    return dict(**r, sg=sg, sn=sn, net_pv=net_pv, v=v, recovery_v=vc,
                prem=premium, premium_by_year=premium_by_year,
                quote=q, reinstatement=float(rip.mean()), relief=relief,
                capital_g=capital_g, capital_n=capital_n, annual_relief=annual_relief,
                capital_charge_weights=discount(years + 1, sc),
                capital_annuity=capital_annuity, capital_alpha=capital_alpha,
                exp_cost=exp_cost, expense_by_year=expense_by_year,
                value=coc * capital_annuity - exp_cost,
                single_year_value=coc * relief - exp_cost,
                breakeven_coc=exp_cost / capital_annuity if capital_annuity > 0 else None,
                max_affordable_premium=float((r["C"] * vc).mean()) + coc * capital_annuity,
                quote_headroom=float((r["C"] * vc).mean()) + coc * capital_annuity - premium,
                dT=delta_tail, eff=delta_tail / premium if premium > 0 else None,
                nlr=sn["m"] / net_earned if net_earned > 0 else None,
                net_earned=net_earned, tvN=npv["tv"],
                var995_net=stat(net_pv, .995)["var"], rol=q.xl_upfront / tr.lim if tr.lim else None,
                chk=dict(ident=float(np.max(np.abs(r["N"] + r["C"] - r["G"]))),
                         xl=float(r["X"].max() / (tr.lim * (1 + tr.rn))) if tr.lim else 0,
                         aggregate=float(r["A"].max()), net=float(r["N"].min())))


def grid(p=Portfolio(), scen=SCEN, trs=TREATIES, pricing=Pricing(), coc=.10):
    if len({s.name for s in scen}) != len(scen) or len({t.name for t in trs}) != len(trs):
        raise ValueError("scenario/treaty names must be unique")
    base_cl = simulate(p)
    quotes = {t.name: quote(base_cl, t, p, pricing) for t in trs}
    samples = {1: base_cl}
    for s in scen:
        if s.freq_scale not in samples:
            samples[s.freq_scale] = simulate(p, s.freq_scale)
    return {(s.name, t.name): evaluate(samples[s.freq_scale], s, t, p,
             fixed_quote=quotes[t.name], pricing=pricing, coc=coc) for s in scen for t in trs}


def robust(g, scen=SCEN, trs=TREATIES, key="value"):
    eligible = [t for t in trs if all(g[s.name, t.name][key] is not None for s in scen)]
    if not eligible:
        raise ValueError("no eligible structures for this objective")
    scores = {t.name: min(g[s.name, t.name][key] for s in scen) for t in eligible}
    return max(scores, key=scores.get), scores


if __name__ == "__main__":
    g = grid()
    print("Fixed Base indications; currency millions; ultimate-loss capital proxy, not SCR")
    for (s, t), r in g.items():
        print(f"{s:24} {t:8} premium={r['prem']:6.2f} net_TVaR99={r['tvN']:7.2f} runoff_value={r['value']:7.2f}")
    print("Worst-case economic value:", robust(g))
