"""mini-bayesTFR: simplified re-implementation of the UN model of the total fertility rate
(Alkema et al. 2011; Raftery et al. 2014), fitted with NUTS (NumPyro) to WPP 2024 data.

Phase II (transition):       f[t+1] = f[t] - g(f[t]; theta_c) + sigma(f[t]) * eps
    g: double-logistic decline, country parameters (Delta1..Delta4, d) drawn from a world distribution.
Phase III (post-transition): f[t+1] = mu_c + rho * (f[t] - mu_c) + s3 * eps
    mu_c ~ N(mu_bar, s_mu), mu_bar ~ U(0, B); the UN uses B = 2.1.

Data: five-year periods 1950-55 to 2020-25. Projections: 15 periods, 2025-30 to 2095-2100.
Usage: python src/minitfr.py [full | hindcast | wide_prior]   (no argument: all three)
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")  # one device per chain

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import pyreadr
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from common import DATA, KOREA, RESULTS

numpyro.set_host_device_count(2)
numpyro.enable_x64()
LN9 = 2 * np.log(9.0)
# Fits used in the slides: index of the last period fitted, upper bound B of the prior on mu_bar.
RUNS = {"full": (14, 2.1), "hindcast": (10, 2.1), "wide_prior": (14, 4.0)}


def read(table):
    return list(pyreadr.read_r(str(DATA / "wpp2024" / f"{table}.rda")).values())[0]


def load_tfr():
    """Country codes, names, period labels and TFR matrix (countries x five-year periods)."""
    estimates = read("tfr5dt")[["country_code", "period", "tfr"]]
    latest = read("tfrproj5dt")
    latest = latest[latest.period == "2020-2025"][["country_code", "period", "tfr"]]
    tfr = pd.concat([estimates, latest])
    tfr = tfr[tfr.country_code < 900]  # codes 900+ are regions
    wide = tfr.pivot(index="country_code", columns="period", values="tfr").dropna()
    names = read("countries").set_index("country_code").name
    return wide.index.values, np.array([names.get(c, str(c)) for c in wide.index]), list(wide.columns), wide.values


def phases(f):
    """Start of Phase II and of Phase III (None if not reached), simplified bayesTFR rules."""
    T = len(f)
    # Phase II starts at the last local maximum above 5.5, else at the global maximum.
    peaks = [t for t in range(T)
             if f[t] > 5.5 and (t == 0 or f[t] >= f[t - 1]) and (t == T - 1 or f[t] >= f[t + 1])]
    s2 = peaks[-1] if peaks else int(np.argmax(f))
    # Phase III starts below 2 with two consecutive increases.
    for t in range(s2 + 1, T - 2):
        if f[t] < 2 and f[t + 1] > f[t] and f[t + 2] > f[t + 1]:
            return s2, t
    return s2, None


def g_dl(f, U, D4, p1, p2, p3, d):
    """Double-logistic decline of the TFR over one period (slow, fast, slow)."""
    D1, D2, D3 = p1 * (U - D4), p2 * (U - D4), p3 * (U - D4)
    a = -d * jax.nn.sigmoid((LN9 / D1) * (f - D4 - D3 - D2 - 0.5 * D1))
    b = d * jax.nn.sigmoid((LN9 / D3) * (f - D4 - 0.5 * D3))
    return a + b


def build(F):
    """Phase of each country and the observed transitions (country index, TFR, next TFR) per phase."""
    info = []
    i2c, x2, y2, i3c, x3, y3 = [], [], [], [], [], []
    for c in range(F.shape[0]):
        s2, s3 = phases(F[c])
        info.append((s2, s3))
        end2 = s3 if s3 is not None else F.shape[1] - 1
        if F[c, s2] > 3.0:
            for t in range(s2, end2):
                i2c.append(c)
                x2.append(F[c, t])
                y2.append(F[c, t + 1])
        if s3 is not None:
            for t in range(s3, F.shape[1] - 1):
                i3c.append(c)
                x3.append(F[c, t])
                y3.append(F[c, t + 1])
    U = np.array([max(F[c, s], 3.0) for c, (s, _) in enumerate(info)])  # TFR when the decline starts
    return info, U, *(np.array(a) for a in (i2c, x2, y2, i3c, x3, y3))


def model(C, U, i2c, x2, y2, i3c, x3, y3, B):
    # Phase II: world distribution of the decline parameters, then one draw per country.
    m4 = numpyro.sample("m4", dist.Normal(0, 1.5))
    s4 = numpyro.sample("s4", dist.HalfNormal(1.0))
    mb = numpyro.sample("mb", dist.Normal(0, 1.5).expand([2]))
    sb = numpyro.sample("sb", dist.HalfNormal(1.0).expand([2]))
    md = numpyro.sample("md", dist.Normal(-1, 1.5))
    sd = numpyro.sample("sd", dist.HalfNormal(1.0))
    s0 = numpyro.sample("s0", dist.Normal(-1.5, 1))
    s1 = numpyro.sample("s1", dist.Normal(0, 0.5))
    with numpyro.plate("country", C):
        z4 = numpyro.sample("z4", dist.Normal(0, 1))
        zb1 = numpyro.sample("zb1", dist.Normal(0, 1))
        zb2 = numpyro.sample("zb2", dist.Normal(0, 1))
        zd = numpyro.sample("zd", dist.Normal(0, 1))
        zm = numpyro.sample("zm", dist.Normal(0, 1))
    D4 = 1.0 + (jnp.minimum(2.5, U - 0.3) - 1.0) * jax.nn.sigmoid(m4 + s4 * z4)
    logits = jnp.stack([mb[0] + sb[0] * zb1, mb[1] + sb[1] * zb2, jnp.zeros(C)], -1)
    P = 0.08 + 0.76 * jax.nn.softmax(logits, -1)
    d = 2.5 * jax.nn.sigmoid(md + sd * zd)
    mean2 = x2 - g_dl(x2, U[i2c], D4[i2c], P[i2c, 0], P[i2c, 1], P[i2c, 2], d[i2c])
    numpyro.sample("obs2", dist.StudentT(5, mean2, jnp.exp(s0 + s1 * (x2 - 4.0))), obs=y2)
    # Phase III: hierarchical AR(1) around each country's long-run level mu.
    mu_bar = numpyro.sample("mu_bar", dist.Uniform(0.0, B))
    s_mu = numpyro.sample("s_mu", dist.HalfNormal(0.5))
    rho = numpyro.sample("rho0", dist.Uniform(0.0, 1.0))
    s3 = numpyro.sample("s3", dist.HalfNormal(0.3))
    mu = mu_bar + s_mu * zm
    if len(x3):
        numpyro.sample("obs3", dist.Normal(mu[i3c] + rho * (x3 - mu[i3c]), s3), obs=y3)


def fit(F, B, seed=0, warmup=1000, samples=1000):
    info, U, i2c, x2, y2, i3c, x3, y3 = build(F)
    mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=warmup, num_samples=samples,
                num_chains=2, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), F.shape[0], jnp.array(U), jnp.array(i2c), jnp.array(x2), jnp.array(y2),
             jnp.array(i3c), jnp.array(x3), jnp.array(y3), B, extra_fields=("diverging",))
    print("divergences:", int(mcmc.get_extra_fields()["diverging"].sum()))
    draws = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    hyper = ["m4", "s4", "mb", "sb", "md", "sd", "s0", "s1", "mu_bar", "s_mu", "rho0", "s3"]
    stats = summary(mcmc.get_samples(group_by_chain=True), group_by_chain=True)
    rhat = {k: float(np.nanmax(stats[k]["r_hat"])) for k in hyper}
    return info, U, draws, rhat, (len(x2), len(x3), len(set(i3c.tolist())))


def project(F, info, U, s, H, seed=1, shock_sd=0.0, no_pull=()):
    """Simulate H five-year periods ahead, for every country and posterior draw.

    shock_sd > 0 adds a common world shock to every country's innovation (correlated countries).
    no_pull: indices of countries whose Phase III is a random walk (rho = 1), so nothing pulls them back.
    """
    rng = np.random.default_rng(seed)
    S, C = s["s0"].shape[0], F.shape[0]
    f = np.repeat(F[:, -1][None, :], S, 0).copy()  # (draws, countries)
    phase3 = np.zeros((S, C), bool)
    for c, (_, s3i) in enumerate(info):
        if s3i is not None:
            phase3[:, c] = True
    _, _, i2c, *_ = build(F)
    has2 = np.zeros(C, bool)
    has2[np.unique(i2c)] = True

    def country_param(z, m, sd):
        """Fitted country effect, or a fresh draw from the world distribution if no Phase II data."""
        z = np.where(has2[None, :], z, rng.standard_normal(z.shape))
        return m[:, None] + sd[:, None] * z

    Ul = np.where(np.isin(np.arange(C), np.unique(i2c)), U, np.maximum(F[:, -1], 3.0))[None, :]
    D4 = 1 + (np.minimum(2.5, Ul - 0.3) - 1) / (1 + np.exp(-country_param(s["z4"], s["m4"], s["s4"])))
    l1 = country_param(s["zb1"], s["mb"][:, 0], s["sb"][:, 0])
    l2 = country_param(s["zb2"], s["mb"][:, 1], s["sb"][:, 1])
    E = np.exp(np.stack([l1, l2, np.zeros_like(l1)], -1))
    P = 0.08 + 0.76 * E / E.sum(-1, keepdims=True)
    d = 2.5 / (1 + np.exp(-country_param(s["zd"], s["md"], s["sd"])))
    in3 = np.array([i is not None for _, i in info])
    zm = np.where(in3[None, :], s["zm"], rng.standard_normal(s["zm"].shape))
    mu = s["mu_bar"][:, None] + s["s_mu"][:, None] * zm
    rho = np.repeat(s["rho0"][:, None], C, 1)
    rho[:, list(no_pull)] = 1.0
    sigmoid = lambda x: 0.5 * (1 + np.tanh(x / 2))
    out = np.zeros((S, C, H))
    for h in range(H):
        common = shock_sd * rng.standard_normal((S, 1))
        e = rng.standard_t(5, (S, C)) * np.sqrt(3 / 5)  # Student t with unit variance
        D1, D2, D3 = (P[..., i] * (Ul - D4) for i in range(3))
        g = (-d * sigmoid((LN9 / D1) * (f - D4 - D3 - D2 - 0.5 * D1))
             + d * sigmoid((LN9 / D3) * (f - D4 - 0.5 * D3)))
        f2 = f - g + np.exp(s["s0"][:, None] + s["s1"][:, None] * (f - 4.0)) * (e + common)
        f3 = mu + rho * (f - mu) + s["s3"][:, None] * (rng.standard_normal((S, C)) + common)
        new = np.where(phase3, f3, f2)
        phase3 = phase3 | ((~phase3) & (f < 2.0) & (new > f))  # Phase III starts at the first increase below 2
        f = np.maximum(new, 0.5)  # no trajectory below 0.5 child, as in the UN model
        out[:, :, h] = f
    return out


def run(name):
    cut, bound = RUNS[name]
    codes, names, periods, F = load_tfr()
    Fc = F[:, :cut + 1]
    info, U, s, rhat, nobs = fit(Fc, bound)
    H = 15 if cut == F.shape[1] - 1 else F.shape[1] - 1 - cut
    proj = project(Fc, info, U, s, H)
    projc = project(Fc, info, U, s, H, shock_sd=0.6)
    low, high = np.quantile(s["mu_bar"], [.025, .975])
    print(f"{name}: periods {periods[0]} to {periods[cut]}, max r_hat {max(rhat.values()):.3f}, "
          f"mu_bar {s['mu_bar'].mean():.3f} [{low:.3f}, {high:.3f}]")
    extra = {}
    if name == "full":  # Korea without the rebound, from the same random draws as proj
        k = int(np.where(codes == KOREA)[0][0])
        extra["proj_korea_no_pull"] = project(Fc, info, U, s, H, no_pull=[k])[:, k, :].astype(np.float32)
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / f"{name}.npz", codes=codes, names=names, periods=np.array(periods), F=F,
                        proj=proj.astype(np.float32), projc=projc.astype(np.float32), mu_bar=s["mu_bar"],
                        rho=s["rho0"], in3=np.array([i is not None for _, i in info]), rhat=str(rhat),
                        nobs=np.array(nobs), **extra)


if __name__ == "__main__":
    for name in sys.argv[1:] or RUNS:
        run(name)
