"""Batched cell-centred IMPES. Shapes (realizations, cells), SI throughout."""
from dataclasses import dataclass

import numpy as np

from . import DAY, MD, MPA
from .fluid_rock import Corey, solve_buckley_leverett_analytical


@dataclass(frozen=True)
class Grid:
    nx: int = 11
    ny: int = 11
    dx: float = 40.
    dy: float = 40.
    h: float = 10.
    phi: float = .22
    p0: float = 22*MPA
    ct: float = 1.2e-9  # common effective rock + fluid storage [1/Pa]
    rw: float = .1
    swi: float = .24

    @property
    def n(self):
        return self.nx * self.ny

    @property
    def pv(self):
        return self.dx*self.dy*self.h*self.phi

    @property
    def xy(self):
        j, i = np.indices((self.ny, self.nx))
        return np.column_stack(((i.ravel()+.5)*self.dx, (j.ravel()+.5)*self.dy))

    def faces(self):
        ids = np.arange(self.n).reshape(self.ny, self.nx)
        l = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
        r = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
        area_over_length = np.where(r-l == 1, self.dy/self.dx, self.dx/self.dy)
        return l, r, self.h*area_over_length

    def wells(self):
        if min(self.nx, self.ny) < 5:
            raise ValueError("Nine-spot needs at least 5 x 5 cells")
        x, y = self.nx//2, self.ny//2
        a, b = self.nx-2, self.ny-2
        def ids(points):
            return np.array([j*self.nx+i for i, j in points])
        return (ids([(1,y), (a,y), (x,1), (x,b)]),
                ids([(1,1), (a,1), (x,y), (1,b), (a,b)]))


def well_index(k, grid):
    """Peaceman isotropic vertical well, zero skin. WI [m³] excludes mobility."""
    re = .14*np.hypot(grid.dx, grid.dy)
    if not 0 < grid.rw < re:
        raise ValueError("Invalid well radius")
    return 2*np.pi*k*grid.h / np.log(re/grid.rw)


@dataclass(frozen=True)
class Controls:
    injection: np.ndarray   # m³/s per injector
    drawdown: np.ndarray | None = None  # relative BHP drawdown targets, Pa
    total: float = 270/DAY
    production: np.ndarray | None = None  # optional fixed liquid offtake per producer

    @classmethod
    def balanced(cls, total=270/DAY):
        return cls(np.full(4, total/4), None, total)


@dataclass
class Run:
    state: tuple  # final pressure and saturation
    oil: np.ndarray   # interval mean by producer, m³/s
    water: np.ndarray
    bhp: np.ndarray   # producer BHP at reporting steps, Pa
    diagnostics: dict
    limits: dict
    injector_bhp: np.ndarray  # injector BHP at the same reporting steps, Pa
    member_limits: dict

    def observations(self):
        return np.stack((self.oil, self.water/(self.oil+self.water), self.bhp), axis=-1)


def _balance(sw, new, pv, pv_new, dt, inj, oil, water):
    """Independent phase inventory residuals normalized by injected phase-total volume."""
    dw = (pv_new*new - pv*sw).sum(axis=1)
    do = (pv_new*(1-new) - pv*(1-sw)).sum(axis=1)
    return (np.max(abs(do+dt*oil.sum(axis=1)))/(dt*inj),
            np.max(abs(dw-dt*(inj-water.sum(axis=1))))/(dt*inj))


def _record(log, dt, cfl, errors, new, fluid):
    if (not np.isfinite(new).all() or new.min() < fluid.swc-1e-12
            or new.max() > 1-fluid.sor+1e-12):
        raise ArithmeticError("Unphysical transport step")
    if max(errors) >= 1e-4:
        raise ArithmeticError(f"Phase balance failed {errors}")
    for key, val in zip(("dt_s", "cfl", "oil_error", "water_error", "sw_min", "sw_max"),
                        (dt, cfl, *errors, new.min(), new.max())):
        log.setdefault(key, []).append(float(val))


def _sum_cells(indices, values, shape):
    return np.bincount(indices, values.ravel(), minlength=shape[0]*shape[1]).reshape(shape)


def _block_pressure(tr, rhs, storage, nx):
    """Block Thomas elimination of the five-point stencil, one grid row per block.

    Adjacent rows couple only through a diagonal. Solve the block RHS and
    propagation matrix together, without building the full dense matrix.
    """
    batch, n = rhs.shape
    ny = n // nx
    split = ny*(nx-1)
    x = tr[:, :split].reshape(batch, ny, nx-1)
    y = tr[:, split:].reshape(batch, ny-1, nx)
    diag = np.full((batch, ny, nx), storage)
    diag[:, :, :-1] += x
    diag[:, :, 1:] += x
    diag[:, :-1] += y
    diag[:, 1:] += y
    idx = np.arange(nx)
    a = np.zeros((batch, nx, nx))
    b = np.zeros((batch, nx, nx+1))
    rows = []
    for j in range(ny):
        if j:
            a[:] = -y[:, j-1, :, None]*rows[-1][:, :, :-1]
        a[:, idx, idx] += diag[:, j]
        a[:, idx[1:], idx[:-1]] -= x[:, j]
        a[:, idx[:-1], idx[1:]] -= x[:, j]
        b[:, :, -1] = rhs[:, j*nx:(j+1)*nx]
        if j:
            b[:, :, -1] += y[:, j-1]*rows[-1][:, :, -1]
        if j < ny-1:
            b[:, idx, idx] = y[:, j]
            rows.append(np.linalg.solve(a, b))
    result = np.empty((batch, ny, nx, 1))
    result[:, -1] = np.linalg.solve(a, b[:, :, -1:])
    for j in reversed(range(ny-1)):
        result[:, j] = rows[j][:, :, -1:] + rows[j][:, :, :-1] @ result[:, j+1]
    return result.reshape(batch, n)


def _pressure(p, source, conductance, mob, l, r, storage, n, nx=None):
    """Solve relative to a pressure datum. Rebuild donor coefficients after any flow reversal."""
    batch = len(p)
    idx = np.arange(n)
    donor = p[:, l] >= p[:, r]
    lm, rm = mob[:, l], mob[:, r]
    block = nx is not None and batch >= 5
    if not block:
        matrix = np.zeros((batch, n, n))
    datum = p.mean(axis=1, keepdims=True)
    rhs = source + storage*(p-datum)
    for _ in range(15):
        tr = conductance*np.where(donor, lm, rm)
        if block:
            pn = _block_pressure(tr, rhs, storage, nx) + datum
        else:
            matrix[:, l, r] = matrix[:, r, l] = -tr
            matrix[:, idx, idx] = 0.
            matrix[:, idx, idx] = storage - matrix.sum(axis=2)
            pn = np.linalg.solve(matrix, rhs[..., None])[..., 0] + datum
        drop = pn[:, l] - pn[:, r]
        updated = drop >= 0
        if not np.any((updated != donor) & (abs(drop) > 1e-6) & (lm != rm)):
            return pn, tr*drop, updated
        donor = updated
    raise ArithmeticError("Pressure upwinding did not settle")


def simulate(k, times, grid=Grid(), controls=None, fluid=Corey(), initial=None, cfl=.82, max_dt=np.inf):
    """Closed rectangular nine-spot. Times in seconds relative to supplied state.

    Producer drawdown targets are scaled by a common factor to enforce total
    liquid offtake. If absent, all producers have equal rate targets.
    """
    k = np.atleast_2d(np.asarray(k, float))
    times = np.asarray(times, float)
    if (k.ndim != 2 or not len(k) or k.shape[1] != grid.n or not np.isfinite(k).all()
            or np.any(k <= 0) or min(grid.ct,grid.dx,grid.dy,grid.h,grid.phi) <= 0
            or grid.phi > 1 or times.ndim != 1 or not np.isfinite(times).all()
            or max_dt <= 0 or not 0 < cfl < 1 or not len(times) or np.any(np.diff(np.r_[0,times]) <= 0)):
        raise ValueError("Check k, grid, storage, CFL and increasing report times")
    controls = controls or Controls.balanced()
    inj, prod = grid.wells()
    qi = np.asarray(controls.injection, float)
    total = controls.total
    if controls.production is not None:
        rates = np.asarray(controls.production, float)
        if (controls.drawdown is not None or rates.shape != prod.shape
                or not np.isfinite(rates).all() or rates.min() <= 0
                or not np.isclose(rates.sum(), total, rtol=1e-12, atol=1e-15)):
            raise ValueError("Producer rates must be positive, sum to total and replace drawdowns")
    if (qi.shape != inj.shape or not np.isfinite(qi).all() or not np.isfinite(total)
            or qi.min() <= 0 or total <= 0 or
            (controls.drawdown is not None and (np.shape(controls.drawdown) != prod.shape
                                                or not np.isfinite(controls.drawdown).all()
                                                or np.min(controls.drawdown) <= 0))):
        raise ValueError("Invalid well controls")
    wi = well_index(k, grid)
    l, r, geom = grid.faces()
    trans = 2*geom/(1/k[:, l]+1/k[:, r])
    offsets = np.arange(len(k))[:, None]*grid.n
    il, ir = (l+offsets).ravel(), (r+offsets).ravel()
    if initial is None:
        p, sw = np.full_like(k, grid.p0), np.full_like(k, grid.swi)
    else:
        p, sw = (np.broadcast_to(a, k.shape).copy() for a in initial)
    if (not np.isfinite(p).all() or not np.isfinite(sw).all() or sw.min() < fluid.swc
            or sw.max() > 1-fluid.sor or 1+grid.ct*(p.min()-grid.p0) <= 0):
        raise ValueError("Invalid initial state")
    qo, qw, bhp = np.empty((3, len(k), len(times), len(prod)))
    ibhp = np.empty((len(k), len(times), len(inj)))
    source = np.zeros_like(k)
    source[:, inj] = qi
    log = {}
    low, high = np.inf, -np.inf
    dd_min, dd_max = np.inf, 0.
    t = 0.
    bound = fluid.slope_bound
    for j, end in enumerate(times):
        oil_sum, water_sum = 0., 0.
        interval = end-t
        while t < end:
            mob, fw = fluid.mobility(sw)
            pi = wi[:, prod]*mob[:, prod]
            if controls.production is not None:
                qp = np.broadcast_to(rates, pi.shape)
            elif controls.drawdown is None:
                qp = np.full_like(pi, total/len(prod))
            else:
                qp = pi*controls.drawdown
                qp *= total/qp.sum(axis=1, keepdims=True)
            source[:, prod] = -qp
            water = qp*fw[:, prod]
            oil = qp-water
            pv = grid.pv*(1+grid.ct*(p-grid.p0))
            # Estimate by largest well throughput, then check true face outflow.
            dt = min(end-t, max_dt, cfl*pv.min()/(max(qi.max(), qp.max())*bound))
            for _ in range(16):
                pn, flux, up = _pressure(p, source, trans, mob, l, r,
                                         grid.pv*grid.ct/dt, grid.n, grid.nx)
                out = (_sum_cells(il, np.maximum(flux,0), k.shape)
                       + _sum_cells(ir, np.maximum(-flux,0), k.shape))
                out[:, prod] += qp
                pv_new = grid.pv*(1+grid.ct*(pn-grid.p0))
                courant = dt*bound*np.max(out/pv)
                if courant > cfl*(1+1e-10):
                    dt *= .98*cfl/courant
                    continue
                wf = flux*np.where(up, fw[:, l], fw[:, r])
                net = _sum_cells(ir, wf, k.shape)-_sum_cells(il, wf, k.shape)
                net[:, inj] += qi
                net[:, prod] -= water
                new = (pv*sw+dt*net)/pv_new
                if pv_new.min() > 0 and new.min() >= fluid.swc-1e-12 and new.max() <= 1-fluid.sor+1e-12:
                    break
                dt *= .5
            else:
                raise ArithmeticError("Adaptive CFL failure")
            errors = _balance(sw, new, pv, pv_new, dt, qi.sum(), oil, water)
            _record(log, dt, courant, errors, new, fluid)
            dd = qp/pi
            pwf = pn[:, prod]-dd
            pinj = pn[:, inj]+qi/(wi[:, inj]*mob[:, inj])
            low = np.minimum(low, np.minimum(pwf.min(1), pinj.min(1)))
            high = np.maximum(high, np.maximum(pwf.max(1), pinj.max(1)))
            dd_min, dd_max = np.minimum(dd_min, dd.min(1)), np.maximum(dd_max, dd.max(1))
            oil_sum += oil*dt
            water_sum += water*dt
            p, sw = pn, new
            t += dt
        qo[:, j], qw[:, j], bhp[:, j] = oil_sum/interval, water_sum/interval, pwf
        ibhp[:, j] = pinj
    per_member = dict(min_bhp_pa=low, max_bhp_pa=high, min_dd_pa=dd_min, max_dd_pa=dd_max)
    limits = {key: val.min() if key.startswith("min") else val.max()
              for key, val in per_member.items()}
    return Run((p, sw), qo, qw, bhp, log, limits, ibhp, per_member)


def line_flood(nx, length=300., t_end=120*DAY, velocity=.12/DAY, phi=.22,
               fluid=Corey(), cfl=.82, permeability=150*MD):
    """1D incompressible IMPES special case, unit area, outlet cell pressure fixed.

    The tridiagonal Neumann/Dirichlet system has constant flux. Back substitution
    from the outlet is exact and linear-time even with variable mobility.
    """
    if nx < 2 or min(velocity, length, t_end, phi) <= 0 or not 0 < cfl < 1:
        raise ValueError("Invalid 1D displacement parameters")
    dx = length/nx
    pv = phi*dx
    x = (np.arange(nx)+.5)*dx
    sw = np.full((1,nx), fluid.swc)
    k = np.broadcast_to(permeability, nx)
    if np.min(k) <= 0:
        raise ValueError("Positive permeability required")
    trans = 2/dx/(1/k[:-1]+1/k[1:])
    t, log = 0., {}
    while t < t_end:
        mob, fw = fluid.mobility(sw)
        tr = trans*mob[0,:-1]
        pressure = np.r_[np.cumsum((velocity/tr)[::-1])[::-1], 0.]
        flux = -np.diff(pressure)*tr
        out = np.r_[flux, velocity]
        dt = min(t_end-t, cfl*pv/(out.max()*fluid.slope_bound))
        water = fw*out
        new = sw + dt/pv*(np.r_[velocity,water[0,:-1]]-water)
        errors = _balance(sw, new, pv, pv, dt, velocity, velocity-water[:,-1:], water[:,-1:])
        _record(log, dt, dt*out.max()*fluid.slope_bound/pv, errors, new, fluid)
        t += dt
        sw = new
    exact = solve_buckley_leverett_analytical(x, t_end, velocity, phi, fluid)
    return dict(nx=nx, length_m=length, velocity_m_s=velocity, porosity=phi, x_m=x, sw=sw[0], analytical=exact.sw, swf=exact.swf,
                v_shock_m_s=exact.v_shock, front_m=exact.v_shock*t_end,
                t_s=t_end, l1=np.mean(abs(sw[0]-exact.sw)), diagnostics=log)
