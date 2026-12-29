"""Constrained coordinate search and decision-date discounted cash flow."""
from dataclasses import dataclass, asdict, replace

import numpy as np

from . import DAY, MD, MPA
from .fluid_rock import Corey
from .history_matching import Experiment
from .simulator import Grid, Controls, simulate, well_index


@dataclass(frozen=True)
class Economics:
    oil_price: float = 460.      # USD/m³
    injection_cost: float = 5.
    produced_water_cost: float = 16.
    opex_year: float = 850000.   # USD/year
    capex: float = 2500000.      # USD at future time zero
    discount: float = .10        # annual effective fraction


@dataclass(frozen=True)
class Constraints:
    min_injection: float = 20/DAY
    max_injection: float = 110/DAY
    min_bhp: float = 14*MPA
    max_bhp: float = 32*MPA
    min_drawdown: float = .08*MPA
    max_drawdown: float = 5.*MPA
    voidage_ratio: float = 1.

    def accepts(self, limits):
        return (self.min_bhp <= limits["min_bhp_pa"] and self.max_bhp >= limits["max_bhp_pa"]
                and self.min_drawdown <= limits["min_dd_pa"]
                and self.max_drawdown >= limits["max_dd_pa"])


def cashflow(oil, water, injection, times, econ=Economics()):
    """Rate arrays [m³/s], interval ends [s]. No tax, no terminal value."""
    years = 365*DAY
    dt = np.diff(np.r_[0,times])
    net = (np.asarray(oil)*econ.oil_price - np.asarray(water)*econ.produced_water_cost
           - np.asarray(injection)*econ.injection_cost - econ.opex_year/years)*dt
    discounted = net/(1+econ.discount)**(np.asarray(times)/years)
    return dict(net_usd=net, discounted_usd=discounted, npv_usd=discounted.sum(axis=-1)-econ.capex)


def tornado(oil, water, injection, times, econ, change=.20):
    rows = []
    for key in ("oil_price", "injection_cost", "produced_water_cost", "discount"):
        values = [cashflow(oil, water, injection, times,
                           replace(econ, **{key:getattr(econ,key)*factor}))["npv_usd"]
                  for factor in (1-change, 1+change)]
        rows.append(dict(parameter=key, low_usd=values[0], high_usd=values[1]))
    return sorted(rows, key=lambda r: abs(r["high_usd"]-r["low_usd"]), reverse=True)


def optimize(log_mean, grid=Grid(), config=Experiment(), history=Controls.balanced(),
             econ=Economics(), constraints=Constraints()):
    """Replay posterior geometric-mean permeability to decision day. No truth inputs."""
    k = MD*np.exp(log_mean)
    ht, ft = config.history_times(), config.times(config.future_s)
    past = simulate(k, ht, grid, history)
    ooip = grid.n*grid.pv*(1-grid.swi)
    past_oil = past.oil[0].sum(1) @ np.diff(np.r_[0,ht])
    dt = np.diff(np.r_[0,ft])
    prod = grid.wells()[1]
    pi0 = well_index(k[prod], grid)*Corey().mobility(past.state[1][0,prod])[0]
    total = history.total
    start_dd = total/len(prod)/pi0
    budget = total*constraints.voidage_ratio
    attempts = feasible = 0

    step = 5*DAY

    def evaluate(qi, dd, max_dt=step):
        nonlocal attempts, feasible
        attempts += 1
        if (qi.min() < constraints.min_injection-1e-14 or qi.max() > constraints.max_injection+1e-14
                or not np.isclose(qi.sum(), budget, rtol=1e-12, atol=1e-15)):
            return None
        run = simulate(k, ft, grid, Controls(qi,dd,total), initial=past.state, max_dt=max_dt)
        if not constraints.accepts(run.limits):
            return None
        feasible += 1
        oil, water = run.oil[0].sum(1), run.water[0].sum(1)
        flow = cashflow(oil, water, qi.sum(), ft, econ)
        return dict(**flow, injection_m3_d=qi*DAY, target_dd_mpa=None if dd is None else dd/MPA,
                    limits=run.limits, oil_m3_s=oil, water_m3_s=water,
                    oil_m3=oil@dt, water_m3=water@dt, recovery=(past_oil+oil@dt)/ooip,
                    water_cut=water[-1]/(water[-1]+oil[-1]), mean_cut=(water@dt)/(total*ft[-1]),
                    so=1-run.state[1][0], diagnostics=run.diagnostics)

    qi = np.full(4,budget/4)
    baseline = evaluate(qi,None)
    if baseline is None:
        raise ValueError("Balanced case infeasible")
    best = baseline
    dd = start_dd
    trace = [best["npv_usd"]]
    # Cyclic pair transfers span the fixed-sum injection plane. Multiplicative
    # drawdown coordinates keep positive targets and allow individual chokes.
    for scale in (1., .5, .25, .125):
        for i,j in ((0,2),(1,3),(0,3),(1,2),(0,1),(2,3)):
            delta = np.zeros_like(qi)
            delta[i], delta[j] = 24*scale/DAY, -24*scale/DAY
            for candidate in (qi+delta, qi-delta):
                trial = evaluate(candidate, dd)
                if trial and trial["npv_usd"] > best["npv_usd"]:
                    best, qi = trial, candidate
        for j in range(len(dd)):
            base = dd.copy()
            for sign in (-1,1):
                candidate = base.copy()
                candidate[j] *= np.exp(sign*.42*scale)
                trial = evaluate(qi,candidate)
                if trial and trial["npv_usd"] > best["npv_usd"]:
                    best, dd = trial, candidate
        trace.append(best["npv_usd"])
    # Independent temporal refinement of the selected pair, no further search.
    n_search, n_ok = attempts, feasible
    check0 = evaluate(np.full(4,budget/4), None, step/2)
    check1 = evaluate(qi, None if best is baseline else dd, step/2)
    if check0 is None or check1 is None:
        raise ArithmeticError("Control constraints violated on refinement")
    refinement = dict(max_dt_s=step/2, gain_usd=check1["npv_usd"]-check0["npv_usd"],
                      gain_rf=check1["recovery"]-check0["recovery"],
                      logs=[check0["diagnostics"],check1["diagnostics"]])
    change = .20
    return dict(baseline=baseline, optimized=best, ooip_m3=ooip, past_oil_m3=past_oil,
                times_s=ft, economics=asdict(econ), constraints=asdict(constraints),
                history_log=past.diagnostics, attempted=n_search, feasible=n_ok,
                max_dt_s=step, refinement=refinement,
                trace_usd=trace, sensitivity_change=change,
                sensitivity=tornado(best["oil_m3_s"], best["water_m3_s"], budget, ft, econ, change),
                gain_usd=best["npv_usd"]-baseline["npv_usd"],
                gain_rf=best["recovery"]-baseline["recovery"])


def risk_metrics(gains, risk_weight=.25, tail=.10):
    """Lower-tail expected shortfall of *gains*, including fractional boundary mass."""
    x = np.asarray(gains, float)
    if (x.ndim != 1 or not len(x) or not np.isfinite(x).all()
            or not 0 < tail <= 1 or not 0 <= risk_weight <= 1):
        raise ValueError("Check paired gains, tail mass and risk weight")
    mass = tail*len(x)
    weights = np.clip(mass-np.arange(len(x)), 0., 1.)
    cvar = np.sort(x) @ weights / mass
    p10, median, p90 = np.percentile(x, [10, 50, 90])
    return dict(mean_usd=x.mean(), median_usd=median, p10_usd=p10, p90_usd=p90,
                cvar_usd=cvar, positive_share=np.mean(x > 0), positive_count=int(np.sum(x > 0)),
                objective_usd=x.mean()-risk_weight*(x.mean()-cvar))


def _controls(case, total):
    dd = case["target_dd_mpa"]
    rates = case.get("production_m3_d")
    return Controls(np.asarray(case["injection_m3_d"])/DAY,
                    None if dd is None else np.asarray(dd)*MPA, total,
                    None if rates is None else np.asarray(rates)/DAY)


def _replay(k, state, control, ft, grid, constraints, econ, step):
    """One frozen decision across the entire ensemble, including any violations."""
    qi = control.injection
    if (qi.min() < constraints.min_injection-1e-14 or qi.max() > constraints.max_injection+1e-14
            or not np.isclose(qi.sum(), control.total*constraints.voidage_ratio, rtol=1e-12, atol=1e-15)):
        raise ValueError("Injection budget or rate bounds violated")
    run = simulate(k, ft, grid, control, initial=state, max_dt=step)
    flow = cashflow(run.oil.sum(-1), run.water.sum(-1), qi.sum(), ft, econ)
    members = [{key: v[i] for key,v in run.member_limits.items()} for i in range(len(k))]
    return dict(npv_usd=flow["npv_usd"], injection_m3_d=qi*DAY,
                production_m3_d=None if control.production is None else control.production*DAY,
                target_dd_mpa=None if control.drawdown is None else control.drawdown/MPA,
                limits=run.limits, member_limits=members, feasible=constraints.accepts(run.limits),
                diagnostics=run.diagnostics, discounted_usd=flow["discounted_usd"])


def _paired(cases, risk_weight, tail):
    base = cases["balanced"]["npv_usd"]
    for row in cases.values():
        row["gains_usd"] = row["npv_usd"]-base
        row["metrics"] = risk_metrics(row["gains_usd"], risk_weight, tail)
    return cases


def _basis(n):
    """Orthonormal Helmert contrasts, spanning the zero-sum rate changes."""
    contrasts = np.tril(np.ones((n-1, n)))
    contrasts[np.arange(n-1), np.arange(1, n)] = -np.arange(1, n)
    return contrasts / np.linalg.norm(contrasts, axis=1, keepdims=True)


def _proposal(plus, minus, risk_weight, tail):
    """Fit separable local quadratics per member. Only simulator scores select plans."""
    linear = (plus-minus)/2
    curvature = np.minimum((plus+minus)/2, 0.)
    x = np.zeros(len(linear))
    mass = tail*linear.shape[1]
    weights = np.clip(mass-np.arange(linear.shape[1]), 0., 1.)/mass
    # Projected subgradient for the lower-tail objective inside the trust region.
    averaged = np.zeros_like(x)
    for j in range(1, 161):
        order = np.argsort(x @ linear + (x*x) @ curvature)
        gradient = linear + 2*x[:, None]*curvature
        direction = (1-risk_weight)*gradient.mean(1) + risk_weight*gradient[:,order] @ weights
        x += direction/(max(np.linalg.norm(direction), 1e-12)*np.sqrt(j))
        x /= max(1., np.linalg.norm(x)/2)
        averaged += x
    return averaged/j


def robust_optimize(log_members, design, grid=Grid(), config=Experiment(),
                    history=Controls.balanced(), risk_weight=.25, tail=.10):
    """Constrained Mean–CVaR search using full-ensemble paired simulations.

    Include the mean-field plan and the balanced plan. Probe symmetric transfers
    of fixed injection and liquid production quotas, then verify joint proposals.
    No member-specific recourse, penalty replacement or filtering of failures.
    """
    k = MD*np.exp(log_members)
    if k.shape != (config.members, grid.n) or config.members < 2:
        raise ValueError("The complete posterior ensemble is required")
    risk_metrics([0.], risk_weight, tail)
    c, econ = Constraints(**design["constraints"]), Economics(**design["economics"])
    ft, step = config.times(config.future_s), design["max_dt_s"]
    past = simulate(k, config.history_times(), grid, history)
    total = history.total
    base = _controls(design["baseline"], total)
    det = _controls(design["optimized"], total)
    candidates = []
    def evaluate(control, dt=step):
        return _replay(k, past.state, control, ft, grid, c, econ, dt)

    balanced, deterministic = evaluate(base), evaluate(det)
    if not balanced["feasible"]:
        raise ValueError("Balanced controls infeasible on the posterior ensemble")
    best = balanced
    score = 0.
    def consider(run):
        nonlocal best, score
        gains = run["npv_usd"]-balanced["npv_usd"]
        metrics = risk_metrics(gains, risk_weight, tail)
        if run["feasible"] and metrics["objective_usd"] > score:
            best, score = run, metrics["objective_usd"]
        candidates.append(dict(**{key:run[key] for key in (
            "injection_m3_d","production_m3_d","target_dd_mpa","limits","feasible")},
            metrics=metrics, gains_usd=gains, best_usd=score))
        return gains

    consider(balanced)
    consider(deterministic)
    ni, np_ = map(len, grid.wells())
    injection, production = _basis(ni), _basis(np_)
    room = min(base.injection.min()-c.min_injection, c.max_injection-base.injection.max())
    # The longest joint proposal has norm 2 × 1.5 in orthonormal coordinates.
    scale = min(total/25, room/3)
    if scale > 0:
        def probe(x):
            qi = base.injection + scale*(x[:ni-1] @ injection)
            qp = total/np_ + scale*(x[ni-1:] @ production)
            return consider(evaluate(Controls(qi, None, total, qp)))
        directions = np.eye(ni+np_-2)
        plus = np.array([probe(x) for x in directions])
        minus = np.array([probe(-x) for x in directions])
        joint = _proposal(plus, minus, risk_weight, tail)
        for factor in (1., .5, 1.5):
            probe(factor*joint)
    coarse = _paired(dict(balanced=balanced, deterministic=deterministic,
                          robust=best.copy()), risk_weight, tail)
    refined = _paired({label:evaluate(_controls(row,total), step/2)
                       for label,row in coarse.items()}, risk_weight, tail)
    if not all(row["feasible"] for cases in (coarse, refined) for row in cases.values()):
        raise ArithmeticError("A reported plan violates full-ensemble constraints")
    return dict(members=len(k), risk_weight=risk_weight, tail=tail, max_dt_s=step,
                history_log=past.diagnostics, candidates=candidates, plans=coarse,
                refinement=dict(max_dt_s=step/2, plans=refined))


def stress_test(log_members, design, grid=Grid(), config=Experiment(), history=Controls.balanced()):
    """Legacy paired mean-field control check, evaluated in two batched runs."""
    c = Constraints(**design["constraints"])
    econ = Economics(**design["economics"])
    k = MD*np.exp(log_members)
    state = simulate(k, config.history_times(), grid, history).state
    cases = [dict() for _ in k]
    for key in ("baseline", "optimized"):
        row = _replay(k, state, _controls(design[key], history.total), config.times(config.future_s),
                      grid, c, econ, design["refinement"]["max_dt_s"])
        for i, limits in enumerate(row["member_limits"]):
            cases[i][key] = dict(npv_usd=row["npv_usd"][i], feasible=c.accepts(limits),
                                 limits=limits, diagnostics=row["diagnostics"])
    for row in cases:
        row["gain_usd"] = row["optimized"]["npv_usd"]-row["baseline"]["npv_usd"]
    gains = np.array([row["gain_usd"] for row in cases
                      if row["baseline"]["feasible"] and row["optimized"]["feasible"]])
    return dict(cases=cases, feasible_pairs=len(gains),
                gain_quantiles_usd=np.percentile(gains,[10,50,90]) if len(gains) else None,
                positive_share=np.mean(gains>0) if len(gains) else None)
