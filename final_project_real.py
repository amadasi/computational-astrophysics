#!/usr/bin/env python3
#REAL VERSION WITH ARGS. Please use this one first!
"""
Model
* Single detector, stationary Gaussian noise with an advanced-LIGO-like PSD
* Compact-binary inspiral at leading (Newtonian, 0PN) order in the frequency
  domain (stationary phase approximation):
        h(f) = sqrt(5/24) pi^(-2/3) (Mc^(5/6) / D) f^(-7/6) exp(i Psi(f))
        Psi  = 2 pi f tc - phic - pi/4 + (3/4) (8 pi Mc f)^(-5/3)
  with Mc the chirp mass and D an effective (face-on) distance.
  Free parameters: theta = (Mc [Msun], D [Mpc], tc [s], phic [rad]).
* Whittle likelihood:  ln L = -(1/2) <d - h | d - h>,
  <a|b> = 4 df Re sum_k a_k conj(b_k) / S_k   (sum over the analysis band).
* Uniform priors on all parameters.

Sampler
Affine-invariant ensemble sampler

Examples
    python gw_mcmc.py
    python gw_mcmc.py --mc 25 --distance 600 --nsteps 8000 --nwalkers 48 --seed 1
    python gw_mcmc.py --save posterior.png --no-show --output chain.npz
"""

import argparse
import time

import numpy as np

MSUN_S = 4.925491025543576e-6     # G*Msun/c^3 [s]
MPC_S = 1.0292712503e14           # Mpc/c [s]

PARAM_NAMES = ["Mc [Msun]", "D [Mpc]", "tc [s]", "phic [rad]"]


# --------------------------------------------------------------------------
# Detector noise and signal model
# --------------------------------------------------------------------------
def psd_aligo(f):
    """Approximate advanced-LIGO one-sided strain PSD [1/Hz] (analytic fit)."""
    x = f / 245.4
    return 1e-48 * (0.0152 * x ** -4 + 0.2935 * x ** (9 / 4) + 2.7951 * x ** 1.5
                    - 6.5080 * x ** 0.75 + 17.7622)


def template(freqs, theta):
    """Frequency-domain Newtonian chirp evaluated on `freqs` [Hz]."""
    mc, dist, tc, phic = theta
    M = mc * MSUN_S
    amp = (np.sqrt(5.0 / 24.0) * np.pi ** (-2.0 / 3.0) * M ** (5.0 / 6.0)
           / (dist * MPC_S) * freqs ** (-7.0 / 6.0))
    psi = (2.0 * np.pi * freqs * tc - phic - np.pi / 4.0
           + 0.75 * (8.0 * np.pi * M * freqs) ** (-5.0 / 3.0))
    return amp * np.exp(1j * psi)


class Posterior:
    """Holds data + noise model and evaluates ln prior, ln likelihood, ln posterior."""

    def __init__(self, freqs, data, psd, df, bounds):
        self.freqs, self.data, self.psd, self.df = freqs, data, psd, df
        self.bounds = np.asarray(bounds, dtype=float)   # shape (ndim, 2)

    def inner(self, a, b):
        return 4.0 * self.df * np.sum((a * np.conj(b)).real / self.psd)

    def log_prior(self, theta):
        inside = np.all((theta >= self.bounds[:, 0]) & (theta <= self.bounds[:, 1]))
        return 0.0 if inside else -np.inf

    def log_like(self, theta):
        r = self.data - template(self.freqs, theta)
        return -0.5 * self.inner(r, r)

    def __call__(self, theta):
        lp = self.log_prior(theta)
        return lp + self.log_like(theta) if np.isfinite(lp) else -np.inf


# --------------------------------------------------------------------------
# MCMC: affine-invariant ensemble sampler (stretch move)
# --------------------------------------------------------------------------
def run_ensemble(logp, p0, nsteps, rng, a=2.0, progress=True):
    """

    p0 : (nwalkers, ndim) starting positions (nwalkers must be even).
    Returns chain (nsteps, nwalkers, ndim), lnp (nsteps, nwalkers),
    mean acceptance fraction.
    """
    nw, nd = p0.shape
    assert nw % 2 == 0 and nw >= 2 * nd, "need an even number of walkers >= 2*ndim"
    p = p0.copy()
    lp = np.array([logp(x) for x in p])
    if not np.all(np.isfinite(lp)):
        raise ValueError("some starting points have zero posterior probability")

    chain = np.empty((nsteps, nw, nd))
    lnp = np.empty((nsteps, nw))
    halves = (np.arange(nw // 2), np.arange(nw // 2, nw))
    n_acc = 0
    t0 = time.perf_counter()

    for i in range(nsteps):
        for k in (0, 1):
            active, other = halves[k], halves[1 - k]
            n = active.size
            comp = p[rng.choice(other, size=n)]                  # complementary walkers
            z = ((a - 1.0) * rng.random(n) + 1.0) ** 2 / a        # z ~ g(z) ∝ 1/sqrt(z)
            prop = comp + z[:, None] * (p[active] - comp)
            lp_new = np.array([logp(x) for x in prop])
            log_ratio = (nd - 1) * np.log(z) + lp_new - lp[active]
            accept = np.log(rng.random(n)) < log_ratio
            p[active[accept]] = prop[accept]
            lp[active[accept]] = lp_new[accept]
            n_acc += accept.sum()
        chain[i], lnp[i] = p, lp
        if progress and (i + 1) % max(1, nsteps // 10) == 0:
            print(f"  step {i + 1:6d}/{nsteps}  "
                  f"acc = {n_acc / (nw * (i + 1)):.2f}  "
                  f"max lnP = {lp.max():.2f}  ({time.perf_counter() - t0:.1f} s)")
    return chain, lnp, n_acc / (nw * nsteps)


def integrated_autocorr_time(x, c=5.0):
    """Integrated autocorrelation time of a 1-D series (FFT + Sokal window)."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    taus = 2.0 * np.cumsum(acf) - 1.0
    window = np.arange(n) < c * taus
    m = np.argmin(window) if not window.all() else n - 1
    return taus[m]


def autocorr_per_param(chain):
    """Mean over walkers of the autocorrelation time, for each parameter."""
    nsteps, nw, nd = chain.shape
    return np.array([np.mean([integrated_autocorr_time(chain[:, w, d])
                              for w in range(nw)]) for d in range(nd)])


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def make_plots(chain, flat, truth, bounds, save, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    pink_cmap = LinearSegmentedColormap.from_list(
        "pinks", ["#FFFFFF", "#FFD1E3", "#FF8DBE", "#E6408A", "#A3125A"])

    nsteps, nw, nd = chain.shape

    # trace plot
    fig, axes = plt.subplots(nd, 1, figsize=(9, 2 * nd), sharex=True)
    for d, ax in enumerate(axes):
        ax.plot(chain[:, :, d], lw=0.4, alpha=0.5)
        ax.axhline(truth[d], color="k", ls="--")
        ax.set_ylabel(PARAM_NAMES[d])
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    if save:
        fig.savefig(save.replace(".png", "_trace.png"), dpi=130)

    # corner plot (hand-made)
    fig2, axes2 = plt.subplots(nd, nd, figsize=(2.6 * nd, 2.6 * nd))
    for i in range(nd):
        for j in range(nd):
            ax = axes2[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                ax.hist(flat[:, i], bins=40, color="hotpink", alpha=0.85)
                ax.axvline(truth[i], color="k", ls="--")
                lo, hi = np.percentile(flat[:, i], [16, 84])
                ax.axvspan(lo, hi, color="tab:orange", alpha=0.2)
                ax.set_yticks([])
            else:
                ax.hist2d(flat[:, j], flat[:, i], bins=40, cmap=pink_cmap)
                ax.plot(truth[j], truth[i], "k+", ms=12, mew=2)
            if i == nd - 1:
                ax.set_xlabel(PARAM_NAMES[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(PARAM_NAMES[i])
            elif j > 0:
                ax.set_yticklabels([])
    fig2.tight_layout()
    if save:
        fig2.savefig(save, dpi=130)
        print(f"Saved {save} and {save.replace('.png', '_trace.png')}")
    if show:
        plt.show()
    plt.close("all")


# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="GW parameter estimation with a hand-written ensemble MCMC.")
    g = p.add_argument_group("simulated signal")
    g.add_argument("--mc", type=float, default=30.0, help="true chirp mass [Msun] (default 30)")
    g.add_argument("--distance", type=float, default=1200.0,
                   help="true effective distance [Mpc] (default 1200)")
    g.add_argument("--tc", type=float, default=2.0, help="true coalescence time [s] (default 2)")
    g.add_argument("--phic", type=float, default=1.0, help="true coalescence phase [rad] (default 1)")
    g.add_argument("--duration", type=float, default=4.0, help="data segment length [s] (default 4)")
    g.add_argument("--flow", type=float, default=20.0, help="lower frequency cutoff [Hz]")
    g.add_argument("--fhigh", type=float, default=300.0, help="upper frequency cutoff [Hz]")
    g.add_argument("--no-noise", action="store_true", help="zero-noise realisation")

    s = p.add_argument_group("sampler")
    s.add_argument("--nwalkers", type=int, default=32, help="ensemble size (even, default 32)")
    s.add_argument("--nsteps", type=int, default=4000, help="steps per walker (default 4000)")
    s.add_argument("--burn", type=float, default=0.3,
                   help="fraction of the chain discarded as burn-in (default 0.3)")
    s.add_argument("--thin", type=int, default=0,
                   help="thinning; 0 = use half the autocorrelation time (default 0)")
    s.add_argument("--init-spread", type=float, default=1e-3,
                   help="initial walker scatter as a fraction of the prior width (default 1e-3)")
    s.add_argument("--stretch-a", type=float, default=2.0, help="stretch-move scale (default 2)")

    p.add_argument("--seed", type=int, default=None, help="random seed")
    p.add_argument("--output", type=str, default=None, help="save chain to this .npz file")
    p.add_argument("--save", type=str, default=None, help="save corner plot (png); trace saved alongside")
    p.add_argument("--no-plot", action="store_true", help="skip plots")
    p.add_argument("--no-show", action="store_true", help="do not open plot windows")
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # ---- simulate data ----------------------------------------------------
    T = args.duration
    df = 1.0 / T
    freqs = np.arange(np.ceil(args.flow / df), np.floor(args.fhigh / df) + 1) * df
    psd = psd_aligo(freqs)
    truth = np.array([args.mc, args.distance, args.tc, args.phic])

    h_true = template(freqs, truth)
    noise = np.zeros_like(h_true) if args.no_noise else (
        np.sqrt(psd / (4 * df)) * (rng.standard_normal(freqs.size)
                                   + 1j * rng.standard_normal(freqs.size)))
    data = h_true + noise

    # uniform priors
    bounds = [(10.0, 60.0), (100.0, 5000.0), (args.tc - 0.1, args.tc + 0.1), (0.0, 2 * np.pi)]
    post = Posterior(freqs, data, psd, df, bounds)

    snr_opt = np.sqrt(post.inner(h_true, h_true))
    print(f"Band {freqs[0]:.1f}-{freqs[-1]:.1f} Hz, {freqs.size} frequency bins, T = {T} s")
    print(f"Injected: Mc={truth[0]}, D={truth[1]}, tc={truth[2]}, phic={truth[3]}")
    print(f"Optimal SNR = {snr_opt:.1f}")
    print(f"ln L at truth = {post.log_like(truth):.2f}\n")

    # ---- initialise walkers in a small ball around the injection ------------
    width = post.bounds[:, 1] - post.bounds[:, 0]
    p0 = truth + args.init_spread * width * rng.standard_normal((args.nwalkers, 4))
    p0 = np.clip(p0, post.bounds[:, 0] + 1e-9, post.bounds[:, 1] - 1e-9)

    # ---- sample -----------------------------------------------------------
    print(f"Running {args.nwalkers} walkers x {args.nsteps} steps ...")
    t0 = time.perf_counter()
    chain, lnp, acc = run_ensemble(post, p0, args.nsteps, rng, a=args.stretch_a)
    elapsed = time.perf_counter() - t0
    n_eval = args.nwalkers * args.nsteps
    print(f"Done: {elapsed:.1f} s ({1e6 * elapsed / n_eval:.0f} us per likelihood call)")
    print(f"Mean acceptance fraction: {acc:.3f}")

    # ---- diagnostics + summary -------------------------------------------
    n_burn = int(args.burn * args.nsteps)
    tau = autocorr_per_param(chain[n_burn:])
    print("\nIntegrated autocorrelation time (steps, after burn-in):")
    for name, t in zip(PARAM_NAMES, tau):
        print(f"  {name:12s} {t:7.1f}")
    thin = args.thin if args.thin > 0 else max(1, int(0.5 * tau.max()))
    kept = chain[n_burn::thin]
    flat = kept.reshape(-1, 4)
    n_post = flat.shape[0]
    ess = args.nwalkers * (args.nsteps - n_burn) / tau.max()
    print(f"Burn-in {n_burn}, thin {thin} -> {n_post} posterior samples "
          f"(effective independent samples ~ {ess:.0f})")
    if (args.nsteps - n_burn) < 50 * tau.max():
        print("WARNING: chain is shorter than ~50 autocorrelation times; "
              "run longer (--nsteps) before trusting the results.")

    print("\nPosterior (median, +/- 68% interval)  vs  truth:")
    for d, name in enumerate(PARAM_NAMES):
        lo, med, hi = np.percentile(flat[:, d], [16, 50, 84])
        print(f"  {name:12s} {med:10.5f}  +{hi - med:.5f} / -{med - lo:.5f}   (true {truth[d]:.5f})")

    if args.output:
        np.savez(args.output, chain=chain, lnp=lnp, truth=truth, bounds=post.bounds,
                 burn=n_burn, thin=thin)
        print(f"\nSaved chain to {args.output}")

    if not args.no_plot:
        make_plots(chain[n_burn:], flat, truth, post.bounds, args.save, not args.no_show)


if __name__ == "__main__":
    main()
