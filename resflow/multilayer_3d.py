"""Layer-major Cartesian IMPES. Depth increases downward, p is oil datum pressure."""
import numpy as np

from . import DAY, MD
from .fluid_rock import Corey
from .simulator import Grid, _balance, _record, well_index

DENSITIES = (850., 1000.)  # oil, water [kg/m³]
G = 9.80665


def _shared_wells(ids, productivity, rate, source, matrix):
    """Eliminate one common datum BHP per well with prescribed total rate."""
    fractions = productivity/productivity.sum(axis=0)
    source[ids] += rate*fractions
    matrix[ids, ids] += productivity
    matrix[ids[:, None], ids[None, :]] -= productivity[:, None]*fractions[None, :]
    return fractions, rate/productivity.sum(axis=0)


def simulate_3d(k, times, kv_kh=.02, fractions=None, gravity=G, grid=Grid(),
                total_m3_d=540., shared_producers=False, max_dt=5*DAY):
    """k [m²] by layer, times [s]. With shared producers, None selects common-BHP injection.

    For isolated completions give fixed fractions and disable shared producers.
    For a controlled injection experiment keep producers commingled in both arms.
    """
    k = np.asarray(k, float)
    times = np.asarray(times, float)
    if (k.ndim != 2 or k.shape[1] != grid.n or not len(k) or not np.isfinite(k).all()
            or k.min() <= 0 or times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(np.r_[0,times]) <= 0) or not np.isfinite([kv_kh,gravity,total_m3_d]).all()
            or kv_kh < 0 or gravity < 0 or total_m3_d <= 0 or max_dt <= 0):
        raise ValueError("Invalid 3D geometry, permeability or time controls")
    nz, n = k.shape
    if fractions is None and not shared_producers:
        fractions = np.full(nz,1/nz)
    if fractions is not None:
        fractions = np.asarray(fractions, float)
        if (fractions.shape != (nz,) or np.any(fractions < 0)
                or not np.isclose(fractions.sum(), 1, atol=1e-10, rtol=0)):
            raise ValueError("Layer fractions must be nonnegative and sum to one")
    k = k.ravel()
    ids = np.arange(k.size)
    offset = np.arange(nz)[:, None]*n
    inj, prod = (x+offset for x in grid.wells())
    wi = well_index(k, grid)
    total = total_m3_d/DAY
    qi, qp = total/inj.shape[1], total/prod.shape[1]
    a, b, geom = grid.faces()
    horizontal = nz*len(a)
    l = np.r_[(a+offset).ravel(), ids[:-n]]
    r = np.r_[(b+offset).ravel(), ids[n:]]
    factor = np.r_[np.tile(geom,nz), np.full((nz-1)*n, kv_kh*grid.dx*grid.dy/grid.h)]
    tr = 2*factor/(1/k[l]+1/k[r])
    head = np.zeros(len(l))
    head[horizontal:] = (DENSITIES[1]-DENSITIES[0])*gravity*grid.h
    def cells(index, x):
        return np.bincount(index, x, minlength=len(k))

    f = Corey()
    p = np.zeros_like(k)  # pressure change from initial oil hydrostat
    sw = np.full_like(k, grid.swi)
    pv = np.full_like(k, grid.pv)
    log = {}
    cum, injected, produced = np.zeros((3,nz))
    down, oil_down = np.zeros((2,nz-1))
    t = 0.
    for end in times:
        while t < end:
            lw, lo = f.krw(sw)/f.mu_w, f.kro(sw)/f.mu_o
            pi = wi*(lw+lo)
            # Active completions implement ideal non-return valves.
            connections = []
            if fractions is None:
                connections.append((inj,qi))
            if shared_producers:
                connections.append((prod,-qp))
            active = [np.ones_like(idx,bool) for idx,_ in connections]
            dt = min(end-t, max_dt)
            for _ in range(18):
                storage = grid.pv*grid.ct/dt
                dp = p[l]-p[r]
                for _ in range(20):
                    source = np.zeros_like(p)
                    if fractions is not None:
                        source[inj] = qi*fractions[:,None]
                        if not shared_producers:
                            source[prod] = -qp*fractions[:,None]
                    mat = np.zeros((len(k),len(k)))
                    well_terms = [_shared_wells(idx,pi[idx]*mask,q,source,mat)
                                  for (idx,q),mask in zip(connections,active)]
                    tw = tr*np.where(dp+head >= 0, lw[l], lw[r])
                    to = tr*np.where(dp >= 0, lo[l], lo[r])
                    trans = tw+to
                    # A vertical connection can also link two well completions.
                    mat[l,r] -= trans
                    mat[r,l] -= trans
                    mat[ids,ids] += storage+cells(l,trans)+cells(r,trans)
                    rhs = source+storage*p+cells(r,tw*head)-cells(l,tw*head)
                    pn = np.linalg.solve(mat,rhs)
                    new_dp = pn[l]-pn[r]
                    changed = False
                    for j, ((idx,q),(weights,offset_p)) in enumerate(zip(connections,well_terms)):
                        bhp = offset_p+(weights*pn[idx]).sum(0)
                        dp_well = bhp-pn[idx]
                        mask = dp_well*q > 0
                        changed |= not np.array_equal(active[j],mask)
                        active[j] = mask
                        source[idx] = pi[idx]*mask*dp_well
                    if not changed and not np.any((tr > 0) & (
                            (((new_dp >= 0) != (dp >= 0)) & (abs(new_dp)>1e-6) & (lo[l]!=lo[r]))
                            | (((new_dp+head >= 0) != (dp+head >= 0))
                               & (abs(new_dp+head)>1e-6) & (lw[l]!=lw[r])))):
                        break
                    dp = new_dp
                else:
                    raise ArithmeticError("3D phase upwinding failed")
                wf, of = tw*(new_dp+head), to*new_dp
                injection = source[inj]
                liquid = -source[prod]
                if min(injection.min(),liquid.min()) < -1e-14:
                    raise ArithmeticError("Well reversal outside model scope")
                water = liquid*(lw/(lw+lo))[prod]
                oil = liquid-water
                out = (cells(l,np.maximum(wf,0)+np.maximum(of,0))
                       + cells(r,np.maximum(-wf,0)+np.maximum(-of,0)))
                out[prod] += liquid
                courant = dt*f.slope_bound*np.max(out/pv)
                if courant > .82:
                    dt *= .8/courant
                    continue
                net = cells(r,wf)-cells(l,wf)
                net[inj] += injection
                net[prod] -= water
                vn = grid.pv*(1+grid.ct*pn)
                new = (pv*sw+dt*net)/vn
                if vn.min()>0 and new.min()>=f.swc and new.max()<=1-f.sor:
                    break
                dt *= .5
            else:
                raise ArithmeticError("3D transport failed to stabilize")
            errors = _balance(sw[None],new[None],pv,vn,dt,total,oil.reshape(1,-1),water.reshape(1,-1))
            _record(log,dt,courant,errors,new,f)
            down += dt*wf[horizontal:].reshape(nz-1,n).sum(1)
            oil_down += dt*of[horizontal:].reshape(nz-1,n).sum(1)
            injected += dt*injection.sum(1)
            produced += dt*water.sum(1)
            cum += dt*oil.sum(1)
            t += dt
            p, sw, pv = pn, new, vn
    ooip = grid.pv*n*(1-grid.swi)
    rf = cum/ooip
    field = sw.reshape(nz,grid.ny,grid.nx)
    remaining = (pv*(1-sw)).reshape(nz,n).sum(1)
    sweep = np.mean(field >= grid.swi+.10, axis=(1,2))
    return dict(sw=field, so=1-field, pressure_change_pa=p.reshape(nz,n),
                mean_sw=field.mean((1,2)), recovery=rf, recovery_sd=rf.std(),
                total_rf=cum.sum()/(nz*ooip), sweep=sweep, sweep_sd=sweep.std(),
                depletion=1-remaining/ooip, oil_m3=cum, water_m3=produced,
                injection_m3=injected, shares=injected/injected.sum(), diagnostics=log,
                water_down_m3=down, oil_down_m3=oil_down)


def compare_3d(log_mean, kv_kh=.02, fractions=(.40,.34,.26), grid=Grid(), max_dt=5*DAY):
    scales = np.array([.45,1.,2.2])
    k = MD*np.exp(log_mean)*scales[:,None]
    days, total = 720., 540.
    def run(split, g=G):
        return simulate_3d(k,[days*DAY],kv_kh,split,g,grid,total,shared_producers=True,max_dt=max_dt)
    a, b, c = run(None), run(fractions), run(fractions,0.)
    return dict(kv_kh=kv_kh, scales=scales, days=days, total_m3_d=total, densities=DENSITIES, max_dt_s=max_dt,
                gravity=G, commingled=a, selective=b, no_gravity=c,
                gain_rf=b["total_rf"]-a["total_rf"], sweep_sw=grid.swi+.10,
                gravity_delta_sw=b["mean_sw"]-c["mean_sw"])
