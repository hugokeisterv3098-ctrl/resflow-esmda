"""Single-realization IMPES with conservative dissolved and sorbed polymer [kg]."""
from dataclasses import asdict, dataclass

import numpy as np

from . import DAY, MD
from .fluid_rock import Corey
from .simulator import Controls, Grid, _balance, _pressure, _record, simulate, well_index


@dataclass(frozen=True)
class Polymer:
    omega: float = .8
    ipv: float = .08
    rrf: float = 1.6
    rock_kg_m3: float = 2650.
    capacity_kg_kg: float = 22e-6
    half_kg_m3: float = .35
    flory: tuple = (2.5, 1.2, .2)  # polynomial for concentration in kg/m³
    relaxation_s: float = .10
    index: float = .55
    shear_factor: float = 2.

    def __post_init__(self):
        if not (0 <= self.omega <= 1 and 0 <= self.ipv < 1 and self.rrf >= 1
                and self.capacity_kg_kg >= 0 and self.half_kg_m3 > 0
                and self.rock_kg_m3 > 0 and 0 < self.index <= 1
                and self.relaxation_s >= 0 and self.shear_factor >= 0
                and len(self.flory) == 3 and min(self.flory) >= 0):
            raise ValueError("Invalid polymer properties")

    def viscosity_ratio(self, c, shear):
        a, b, d = self.flory
        return 1 + c*(a+c*(b+c*d))*(1+(self.relaxation_s*shear)**2)**((self.index-1)/2)

    def partition(self, mass, volume, capacity):
        # Solve V*C + A*C/(H+C) = M. Rationalize the positive root for b >= 0.
        h = self.half_kg_m3
        b = volume*h + capacity - mass
        root = np.sqrt(b*b + 4*volume*h*mass)
        c = np.where(b >= 0, 2*h*mass/(root+np.maximum(b, 0)), (root-b)/(2*volume))
        return c, capacity*c/(h+c)

    def mobility(self, fluid, sw, c, peak, shear, feed):
        # Todd–Longstaff: partial mixing of water and full-strength solution.
        if feed == 0:
            return *fluid.mobility(sw), c
        x = np.minimum(c/feed, 1.)
        mixed = self.viscosity_ratio(c, shear)**self.omega
        polymer = mixed*self.viscosity_ratio(np.maximum(c, feed), shear)**(1-self.omega)
        inv = (1-x)/mixed + x/polymer
        resistance = 1 + (self.rrf-1)*peak/(self.half_kg_m3+peak)
        w = fluid.krw(sw)*inv/(fluid.mu_w*resistance)
        o = fluid.kro(sw)/fluid.mu_o
        return w+o, w/(w+o), c/(polymer*inv)


def transport(k, times, initial, feed, stop, model=Polymer(), grid=Grid(), max_dt=5*DAY):
    """Balanced nine-spot from a polymer-free restart. Times [s] include slug end."""
    times = np.asarray(times, float)
    k = np.asarray(k, float)
    if (k.shape != (grid.n,) or not np.all(np.isfinite(k) & (k > 0))
            or times.ndim != 1 or not np.isfinite(times).all() or stop not in times
            or not np.all(np.diff(np.r_[0, times]) > 0) or not 0 <= feed <= 5 or max_dt <= 0):
        raise ValueError("Check permeability, report times, slug end and feed")
    f, controls = Corey(), Controls.balanced()
    inj, prod = grid.wells()
    qi, total = controls.injection, controls.total
    qp = total/len(prod)
    source = np.zeros(grid.n)
    source[inj], source[prod] = qi, -qp
    l, r, geom = grid.faces()
    tr = 2*geom/(1/k[l]+1/k[r])
    wi = well_index(k, grid)
    p, sw = (np.asarray(a, float).reshape(grid.n).copy() for a in initial)
    capacity = grid.pv*(1/grid.phi-1)*model.rock_kg_m3*model.capacity_kg_kg
    c, peak, shear, ads = np.zeros((4, grid.n))
    pv = grid.pv*(1+grid.ct*(p-grid.p0))
    mass = np.zeros(grid.n)
    t = injected = produced = high = 0.
    log, oil_rate, dose, inventory, well_cut = {}, [], [], [], []
    def cells(ids, flux):
        return np.bincount(ids, flux, minlength=grid.n)

    for end in times:
        interval = end-t
        oil_sum = np.zeros(len(prod))
        dose_sum = 0.
        while t < end:
            mob, fw, cp = model.mobility(f, sw, c, peak, shear, feed)
            water = qp*fw[prod]
            oil = qp-water
            cin = feed if t < stop else 0.
            dt = min(end-t, max_dt)
            for _ in range(20):
                pn, flux, up = _pressure(p[None], source[None], tr, mob[None], l, r,
                                         grid.pv*grid.ct/dt, grid.n)
                pn, flux = pn[0], flux[0]
                donor = np.where(up[0], l, r)
                out = cells(donor, abs(flux))
                out[prod] += qp
                wf = flux*fw[donor]
                wout = cells(donor, abs(wf))
                wout[prod] += water
                courant = dt*max(f.slope_bound*np.max(out/pv),
                                  np.max(wout/(pv*sw*(1-model.ipv))))
                if courant > .82:
                    dt *= .8/courant
                    continue
                net = cells(r, wf)-cells(l, wf)
                net[inj] += qi
                net[prod] -= water
                vn = grid.pv*(1+grid.ct*(pn-grid.p0))
                new = (pv*sw+dt*net)/vn
                pf = wf*cp[donor]
                loss = water*cp[prod]
                net_p = cells(r, pf)-cells(l, pf)
                net_p[inj] += qi*cin
                net_p[prod] -= loss
                mn = mass + dt*net_p
                if (min(vn) > 0 and min(new) >= f.swc and max(new) <= 1-f.sor
                        and mn.min() >= 0):
                    break
                dt *= .5
            else:
                raise ArithmeticError("Polymer transport failed to stabilize")
            errors = _balance(sw[None], new[None], pv, vn, dt, total, oil[None], water[None])
            _record(log, dt, courant, errors, new, f)
            added = dt*total*cin
            injected += added
            dose_sum += added
            produced += dt*loss.sum()
            accessible = vn*new*(1-model.ipv)
            c, ads = model.partition(mn, accessible, capacity)
            mass = c*accessible+ads
            err = abs(mass.sum()+produced-injected)/(injected or 1.)
            if not err < 1e-4:
                raise ArithmeticError("Polymer inventory imbalance")
            log.setdefault("polymer_error", []).append(err)
            peak = np.maximum(peak, c)
            # Lagged scalar Darcy throughput per representative horizontal face.
            throughput = .5*(cells(l, abs(wf))+cells(r, abs(wf)))
            throughput[inj] += .5*qi
            throughput[prod] += .5*water
            shear = model.shear_factor*throughput/(grid.h*np.sqrt(grid.dx*grid.dy*k*grid.phi))
            high = max(high, np.max(pn[inj]+qi/(wi[inj]*mob[inj])))
            oil_sum += dt*oil
            t += dt
            p, sw, pv = pn, new, vn
        if end == stop:
            slug_field = c.copy()
        inventory.append([injected, produced, (c*accessible).sum(), ads.sum()])
        dose.append(dose_sum)
        well_cut.append(1-oil_sum/(interval*qp))
        oil_rate.append(oil_sum.sum()/interval*DAY)
    return dict(oil_m3_d=np.array(oil_rate), so=1-sw, final_pv_m3=pv, diagnostics=log,
                dose_kg=np.array(dose), slug_end_ppm=slug_field*1000, final_ppm=c*1000,
                inventory_kg=np.array(inventory), max_injector_pa=high, well_cut=np.array(well_cut))


def compare_eor(log_mean, ppm=1500., slug_pv=.35, oil_usd_bbl=73., polymer_usd_kg=3.,
                discount=.10, capex_usd=600000., model=Polymer(), grid=Grid(), start_day=360.,
                max_dt=5*DAY):
    """Same history, rate budget and report boundaries. Discount at interval ends."""
    values = [ppm, slug_pv, oil_usd_bbl, polymer_usd_kg, discount, capex_usd]
    if not (np.isfinite(values).all() and min(values) >= 0 and ppm <= 3000
            and slug_pv <= .6 and discount <= 1):
        raise ValueError("Invalid EOR scenario")
    k = np.exp(log_mean)*MD
    rate = Controls.balanced().total*DAY
    start, horizon, step = start_day, 1200., 30.
    if not np.isfinite(start) or start <= 0 or start % step:
        raise ValueError("Start on a positive monthly reporting day")
    history = simulate(k, np.arange(step, start+1, step)*DAY, grid)
    stop = slug_pv*grid.pv*grid.n/rate
    if stop >= horizon:
        raise ValueError("Slug must finish before forecast ends")
    days = np.arange(step, horizon+1, step)
    active = ppm*stop > 0
    if active:
        days = np.unique(np.r_[days[abs(days-stop)>1e-8], stop])
    times = days*DAY
    dt = np.diff(np.r_[0, days])
    base = simulate(k, times, grid, initial=history.state, max_dt=max_dt)
    a = dict(oil_m3_d=base.oil[0].sum(1)*DAY, so=1-base.state[1][0],
             final_pv_m3=grid.pv*(1+grid.ct*(base.state[0][0]-grid.p0)),
             well_cut=base.water[0]/(base.water[0]+base.oil[0]),
             diagnostics=base.diagnostics, max_injector_pa=base.limits["max_bhp_pa"])
    if active:
        b = transport(k, times, history.state, ppm/1000, stop*DAY, model, grid, max_dt)
    else:
        b = dict(a, dose_kg=np.zeros_like(days), slug_end_ppm=np.zeros(grid.n),
                 final_ppm=np.zeros(grid.n), inventory_kg=np.zeros((len(days),4)),
                 diagnostics=dict(a["diagnostics"], polymer_error=[0.]*len(base.diagnostics["dt_s"])))
    threshold = grid.swi+.10
    for case in (a,b):
        case["water_cut"] = 1-case["oil_m3_d"]/rate
        case["sweep"] = np.mean(1-case["so"] >= threshold)
        case["oil_m3"] = case["oil_m3_d"]@dt
    delta = (b["oil_m3_d"]-a["oil_m3_d"])*dt
    bbl, density, water_cost = 6.28981, .85, 16.
    discounts = (1+discount)**(-days/365)
    gross = delta*(oil_usd_bbl*bbl+water_cost)
    capex = capex_usd if active else 0.
    cash = (gross-b["dose_kg"]*polymer_usd_kg)*discounts
    prices = np.unique(np.r_[np.arange(0., 13., 2.), polymer_usd_kg])
    npvs = gross@discounts-prices*(b["dose_kg"]@discounts)-capex
    tons = b["dose_kg"].sum()/1000
    f = Corey()
    ref_shear = 1.
    m = f.krw_end*f.mu_o/(f.kro_end*f.mu_w)
    feed = ppm/1000 if active else 0.
    ratio = model.viscosity_ratio(feed, ref_shear)*(1+(model.rrf-1)*feed/(model.half_kg_m3+feed))
    gap = a["water_cut"]-b["water_cut"]
    drawdown = np.maximum.accumulate(b["water_cut"])-b["water_cut"]
    trough = drawdown.argmax()
    peak = b["water_cut"][:trough+1].argmax()
    return dict(time_days=start+days, start_day=start, stop_day=start+stop, ppm=ppm, max_dt_s=max_dt,
                slug_pv=slug_pv, rate_m3_d=rate, model=asdict(model), water=a, polymer=b,
                oil_usd_bbl=oil_usd_bbl, polymer_usd_kg=polymer_usd_kg, discount=discount,
                capex_usd=capex, bbl_m3=bbl, oil_t_m3=density, water_usd_m3=water_cost,
                gain_m3=delta.sum(), polymer_t=tons, gain_t_t=delta.sum()*density/tons if tons else None,
                discounted_usd=cash, gain_usd=cash.sum()-capex, prices=prices, npvs_usd=npvs,
                mobility_water=m, mobility_polymer=m/ratio, shear_ref_s=ref_shear,
                sweep_sw=threshold, max_cut_gap=gap.max(), gap_day=start+days[gap.argmax()],
                cut_drop=drawdown[trough], peak_day=start+days[peak], trough_day=start+days[trough],
                inventory_columns=["injected","produced","free","adsorbed"])
