"""Synthetic twin experiment and localized stochastic ES-MDA (Emerick & Reynolds)."""
from dataclasses import dataclass, replace

import numpy as np

from . import DAY, MD, MPA
from .simulator import Grid, Controls, simulate


def geometric_alpha(steps, ratio):
    """Decreasing observation-error inflation, with unit total precision."""
    if not isinstance(steps, int) or steps < 1 or not 0 < ratio < 1:
        raise ValueError("Positive integer steps and a decay ratio in (0, 1) required")
    scale = ratio**np.arange(steps, dtype=float)
    return tuple(scale * np.sum(1/scale))


def adaptive_alpha(steps, initial_mse):
    """Temper large historical innovations more strongly in early passes."""
    if not np.isfinite(initial_mse) or initial_mse < 0 or steps < 1:
        raise ValueError("Invalid initial mismatch or pass count")
    ratio = np.clip(max(1., initial_mse)**(-.5/steps), .5, .9)
    return geometric_alpha(steps, ratio)


@dataclass(frozen=True)
class Experiment:
    members: int = 40
    alpha: tuple = geometric_alpha(4, .7)
    adaptive: bool = True
    seed: int = 2026
    history_s: float = 360*DAY
    future_s: float = 360*DAY
    report_s: float = 30*DAY
    monitor_s: float = 10*DAY
    startup_s: float = DAY
    sigma: tuple = (2.5/DAY, .04, .20*MPA)
    field_sigma: float = .675/DAY  # independent export meter, 0.25% of rated capacity
    radius_m: float = 160.  # nearest injector-producer spacing
    relaxation: float = .20
    correlation_m: float = 115.
    log_std: float = .50
    background_md: float = 135.
    channel_log_contrast: float = 1.45
    rcond: float = 1e-8

    def times(self, duration):
        return np.r_[np.arange(self.report_s, duration, self.report_s), duration]

    def history_times(self):
        return np.unique(np.r_[min(self.startup_s, self.history_s),
                               np.arange(self.monitor_s, self.history_s, self.monitor_s),
                               self.history_s])


@dataclass(frozen=True)
class History:
    times_s: np.ndarray
    producers: np.ndarray
    injector_bhp: np.ndarray
    field_oil: np.ndarray

    def validate(self, grid, config):
        times = config.history_times()
        inj, prod = grid.wells()
        if (not np.array_equal(self.times_s, times)
                or self.producers.shape != (len(times), len(prod), 3)
                or self.injector_bhp.shape != (len(times), len(inj))
                or self.field_oil.shape != times.shape or not np.isfinite(self.field_oil).all()
                or not np.isfinite(self.producers).all()
                or not np.isfinite(self.injector_bhp).all()):
            raise ValueError("Expected finite observations at strictly historical report times")


def distances(a, b):
    return np.linalg.norm(a[:, None, :]-b[None, :, :], axis=-1)


def gaspari_cohn(distance, radius):
    """Compact support at twice the radius."""
    if radius <= 0:
        raise ValueError("Radius must be positive")
    x = np.abs(np.asarray(distance)/radius)
    inner = 1 - 5*x**2/3 + 5*x**3/8 + x**4/2 - x**5/4
    outer = (4 - 5*x + 5*x**2/3 + 5*x**3/8 - x**4/2
             + x**5/12 - 2/(3*np.maximum(x, 1.)))
    return np.maximum(0., np.where(x <= 1, inner, np.where(x < 2, outer, 0.)))


def draw_fields(grid, config):
    """Independent draws sharing only a geological trend and covariance. Log(k / mD)."""
    truth_stream, prior_stream, obs_stream, _ = np.random.SeedSequence(
        config.seed).spawn(4)
    xy = grid.xy
    x, y = (xy / [grid.nx*grid.dx, grid.ny*grid.dy]).T
    channel = np.exp(-.5*((y-.5-.11*np.sin(2*np.pi*x))/.085)**2)
    trend = np.log(config.background_md) + config.channel_log_contrast*channel
    cov = config.log_std**2*np.exp(-distances(xy,xy)/config.correlation_m)
    chol = np.linalg.cholesky(cov)
    truth = trend + chol @ np.random.default_rng(truth_stream).normal(size=grid.n)
    z = np.random.default_rng(prior_stream).normal(size=(config.members, grid.n))
    prior = trend + z @ chol.T
    if np.any(np.all(prior == truth, axis=1)):
        raise ValueError("Truth in prior")
    return truth, prior, np.random.default_rng(obs_stream)


def check_alpha(alpha):
    a = np.asarray(alpha, float)
    if (a.ndim != 1 or not np.isfinite(a).all() or np.any(a <= 0)
            or not np.isclose((1/a).sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError("ES-MDA requires positive inflation with sum(1/alpha) = 1")


def truncated_inverse(matrix, rcond):
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    use = s > s[0]*rcond
    return (vt[use].T/s[use]) @ u[:, use].T


def update(models, predictions, target, alpha, localization, perturbations, rcond, relaxation):
    """Predictions and target already whitened by known observation standard deviations."""
    a = models-models.mean(0)
    b = predictions-predictions.mean(0)
    norm = len(models)-1
    cxy = (a.T @ b/norm)*localization[0]
    cyy = (b.T @ b/norm)*localization[1]
    # The Schur product is PSD. If even the trace bound excludes truncation,
    # solve directly instead of forming an unnecessary full SVD inverse.
    system = cyy + alpha*np.eye(len(target))
    if alpha > rcond*(alpha + np.trace(cyy)):
        gain = np.linalg.solve(system, cxy.T).T
    else:
        gain = cxy @ truncated_inverse(system, rcond)
    innovation = target + np.sqrt(alpha)*perturbations - predictions
    analysis = models + innovation @ gain.T
    # Relaxation to prior spread (RTPS), preserving the analysis mean at each cell.
    spread = analysis.std(0)
    lost = np.maximum(0., a.std(0)-spread)
    return analysis + (analysis-analysis.mean(0)) * (relaxation*lost/np.maximum(spread, 1e-14))


def assimilate(prior, historical_data, grid, config, controls, *, pressure="all", meter=True):
    """Only historical observations enter this API. No truth or future arguments."""
    check_alpha(config.alpha)
    if not isinstance(historical_data, History):
        raise ValueError("Timestamped historical data required")
    historical_data.validate(grid, config)
    if (pressure not in ("none", "producers", "all") or not 0 <= config.relaxation < 1
            or not np.isfinite(config.sigma).all() or min(config.sigma) <= 0
            or not np.isfinite(config.field_sigma) or config.field_sigma <= 0
            or prior.shape != (config.members, grid.n) or config.members < 2):
        raise ValueError("Check ensemble size, observation errors, channels and relaxation")
    times = historical_data.times_s
    injectors, producers = grid.wells()
    well_ids = np.r_[np.repeat(producers, 3), injectors]
    channels = np.r_[np.tile(np.arange(3),len(producers)), np.full(len(injectors), 2)]
    keep = np.ones(len(well_ids), bool)
    if pressure == "none":
        keep = channels != 2
    elif pressure == "producers":
        keep[-len(injectors):] = False

    def whiten(prod, inj, field):
        values = np.concatenate((prod.reshape(*inj.shape[:-1], -1), inj), axis=-1)
        wells = (values/np.asarray(config.sigma)[channels])[..., keep]
        return np.concatenate((wells, field[..., None]/config.field_sigma), axis=-1) if meter else wells

    target = whiten(historical_data.producers, historical_data.injector_bhp,
                    historical_data.field_oil).ravel()
    # A field measurement has distributed support. Project the same GC kernel
    # onto the sum of producing-well footprints and normalize its diagonal.
    kernel = gaspari_cohn(distances(grid.xy, grid.xy), config.radius_m)
    support = np.eye(grid.n)[well_ids[keep]]
    if meter:
        weights = np.zeros(grid.n)
        weights[producers] = 1.
        support = np.vstack((support, weights/np.sqrt(weights @ kernel @ weights)))
    cross = kernel @ support.T
    localization = (np.tile(cross, (1,len(times))),
                    np.tile(support @ cross, (len(times),len(times))))
    models = prior.copy()
    perturb = np.random.default_rng(np.random.SeedSequence(config.seed).spawn(4)[3])
    scores, logs = [], []
    for step in range(len(config.alpha)+1):
        run = simulate(np.exp(models)*MD, times, grid, controls)
        logs.append(run.diagnostics)
        if step == 0:
            first = run
        preds = whiten(run.observations(), run.injector_bhp, run.oil.sum(-1)).reshape(len(prior), -1)
        scores.append(np.mean((preds-target)**2))
        if step < len(config.alpha):
            # Share the perturbations of common channels across ablation runs.
            z = perturb.normal(size=(len(prior), len(times), len(well_ids)+1))
            z -= z.mean(axis=0)
            models = update(models, preds, target, config.alpha[step], localization,
                            z[..., np.r_[keep, meter]].reshape(preds.shape), config.rcond, config.relaxation)
    return models, first, run, scores, logs


def _field(history, future, dt):
    oil = np.concatenate((history.oil, future.oil), axis=1).sum(-1)
    water = np.concatenate((history.water, future.water), axis=1).sum(-1)
    return np.stack((oil*DAY, water/(oil+water), np.cumsum(oil*dt, axis=1)), axis=-1)


def _rmse(a, b):
    return np.sqrt(np.mean((a-b)**2))


def historical_schedule(prior, data, grid, config, controls):
    """Estimate the geometric ratio from historical innovations only."""
    data.validate(grid, config)
    check_alpha(config.alpha)
    if not config.adaptive:
        return config
    initial = simulate(np.exp(prior)*MD, data.times_s, grid, controls)
    residuals = ((initial.observations()-data.producers)/config.sigma,
                 (initial.injector_bhp-data.injector_bhp)/config.sigma[2],
                 (initial.oil.sum(-1)-data.field_oil)/config.field_sigma)
    mse = sum(np.sum(r**2) for r in residuals)/sum(r.size for r in residuals)
    return replace(config, alpha=adaptive_alpha(len(config.alpha), mse))


def rolling_calibration(prior, data, grid, config, controls):
    """Rolling-origin quantile residuals, using only measurements before the decision.

    Refit from the unmodified prior at each origin, including its own inflation
    schedule. Correlated windows preclude an exchangeable coverage guarantee.
    """
    data.validate(grid, config)
    t, period = data.times_s, config.report_s
    rows = []
    for start in np.arange(2*period, config.history_s, period):
        if start not in t:
            continue
        n = np.searchsorted(t, start, side="right")
        train = History(t[:n], data.producers[:n], data.injector_bhp[:n], data.field_oil[:n])
        cfg = historical_schedule(prior, train, grid, replace(config, history_s=start), controls)
        fields, _, run, _, _ = assimilate(prior, train, grid, cfg, controls)
        held = simulate(np.exp(fields)*MD, t[n:]-start, grid, controls, initial=run.state)
        for end in np.arange(start+period, config.history_s+1, period):
            if end not in t or end-period not in t:
                continue
            mask = (t[n:] > end-period) & (t[n:] <= end)
            weights = np.diff(t[n-1:])[mask]/period
            rates = held.oil.sum(-1)[:,mask] @ weights * DAY
            measured = data.field_oil[n:][mask] @ weights * DAY
            low, high = np.percentile(rates, [10,90])
            rows.append(dict(start_s=start, end_s=end, low=low, high=high, meter=measured,
                             score=max(low-measured, measured-high)))
    if not rows:
        raise ValueError("Calibration requires aligned history and at least three report periods")
    # A decision covers a trajectory. Give each origin one worst-month score,
    # so an early origin with many leads cannot dominate the empirical rank.
    origins = sorted({row["start_s"] for row in rows})
    scores = [max(r["score"] for r in rows if r["start_s"] == t0) for t0 in origins]
    rank = min(len(scores), int(np.ceil(.8*(len(scores)+1))))
    margin = max(0., sorted(scores)[rank-1])
    return dict(rows=rows, origin_scores=scores, rank=rank, margin_m3_d=margin)


def score_interval(matching, margin, total):
    """Score an already fixed margin, leaving all raw quantiles intact."""
    blind = slice(matching["history_rows"], None)
    raw = matching["posterior"]["quantiles"]
    lower = np.maximum(0., raw[0,blind,0]-margin)
    upper = np.minimum(total*DAY, raw[2,blind,0]+margin)
    actual = matching["reference"][blind,0]
    return dict(lower_m3_d=lower, upper_m3_d=upper, blind_width=np.mean(upper-lower),
                blind_coverage=np.mean((actual >= lower) & (actual <= upper)))


def experiment(grid=Grid(), config=Experiment(), controls=Controls.balanced(), *,
               calibrate=True, ablate=True):
    truth, prior, noise = draw_fields(grid, config)
    ht, ft = config.history_times(), config.times(config.future_s)
    true_h = simulate(np.exp(truth)*MD, ht, grid, controls)
    observed = true_h.observations()[0] + noise.normal(size=true_h.observations()[0].shape)*config.sigma
    inj = true_h.injector_bhp[0] + noise.normal(size=true_h.injector_bhp[0].shape)*config.sigma[2]
    field_oil = true_h.oil[0].sum(-1) + noise.normal(size=len(ht))*config.field_sigma
    data = History(ht, observed, inj, field_oil)
    calibration = rolling_calibration(prior, data, grid, config, controls) if calibrate else None
    config = historical_schedule(prior, data, grid, config, controls)
    posterior, prior_h, post_h, scores, logs = assimilate(prior, data, grid, config, controls)
    ablation = {}
    for mode in (("none", "producers", "no_meter") if ablate else ()):
        fields, _, _, _, diagnostics = assimilate(prior, data, grid, config, controls,
            pressure="all" if mode == "no_meter" else mode, meter=mode != "no_meter")
        logs.extend(diagnostics)
        avg = fields.mean(0)
        ablation[mode] = dict(log_rmse=_rmse(avg, truth), corr=np.corrcoef(avg, truth)[0,1])

    # Forecast only after the final analysis has been frozen. Each run resumes its own state.
    times = np.r_[ht, config.history_s+ft]
    dt = np.diff(np.r_[0,times])
    logs.append(true_h.diagnostics)
    def extend(models, history):
        future = simulate(np.exp(models)*MD, ft, grid, controls, initial=history.state)
        logs.append(future.diagnostics)
        return _field(history, future, dt), future.observations()

    reference, future_truth = extend(truth, true_h)
    reference = reference[0]
    qo = field_oil
    # Equal liquid rates in history, so aggregate cut is the mean of well cuts.
    field_obs = np.column_stack((qo*DAY, observed[:,:,1].mean(1), np.cumsum(qo*dt[:len(ht)])))
    out = dict(truth=truth, time_days=times/DAY, history_rows=len(ht), noisy_wells_si=observed,
               noisy_injector_bhp_pa=inj, history_times_s=ht, ablation=ablation,
               noisy_field_oil_si=field_oil, observation_count=observed.size+inj.size+len(ht),
               alpha=config.alpha,
               field_observed=field_obs, reference=reference, mismatch=scores,
               mismatch_drop=1-scores[-1]/scores[0], logs=logs,
               field_columns=["oil_m3_day", "water_cut", "cum_oil_m3"],
               well_columns=["oil_m3_s", "water_cut", "bhp_pa"], percentiles=[10,50,90])
    for label, models, history in (("prior",prior,prior_h), ("posterior",posterior,post_h)):
        field, forecast = extend(models, history)
        avg = models.mean(0)
        spread = models.std(0, ddof=1)
        quant = np.percentile(field, out["percentiles"], axis=0)
        blind = slice(len(ht),None)
        out[label] = dict(log_members=models, mean=avg, std=spread, mean_std=spread.mean(),
                          log_rmse=_rmse(avg,truth), corr=np.corrcoef(avg,truth)[0,1],
                          quantiles=quant, blind_oil_rmse=_rmse(quant[1,blind,0], reference[blind,0]),
                          blind_cut_rmse=_rmse(quant[1,blind,1], reference[blind,1]),
                          blind_well_rmse=np.sqrt(np.mean(((forecast.mean(0)-future_truth[0])
                                                          /config.sigma)**2)),
                          blind_width=(quant[2,blind,0]-quant[0,blind,0]).mean(),
                          blind_coverage=np.mean((quant[0,blind,0] <= reference[blind,0]) &
                                                 (reference[blind,0] <= quant[2,blind,0])))
    out["shrinkage"] = 1-out["posterior"]["mean_std"]/out["prior"]["mean_std"]
    if calibration is not None:
        calibration.update(score_interval(out, calibration["margin_m3_d"], controls.total))
        out["calibration"] = calibration
    return out
