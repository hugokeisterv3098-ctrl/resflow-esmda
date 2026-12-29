"""Recompute the numerical archive, then render all public outputs from its JSON."""
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".mplcache"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from resflow import DAY, MD, MPA, __version__
from resflow.polymer_eor import compare_eor
from resflow.multilayer_3d import compare_3d
from resflow.fluid_rock import Corey
from resflow.simulator import Grid, Controls, line_flood
from resflow.history_matching import Experiment, experiment, score_interval
from resflow.optimization import optimize, robust_optimize


def compute():
    grid, config, controls = Grid(), Experiment(), Controls.balanced()
    sizes = [50, 100, 200, 400]
    validation = [line_flood(n) for n in sizes]
    order = -np.polyfit(np.log(sizes), np.log([v["l1"] for v in validation]), 1)[0]
    matching = experiment(grid, config, controls)
    design = optimize(matching["posterior"]["mean"], grid, config, controls)
    risk = robust_optimize(matching["posterior"]["log_members"], design, grid, config, controls)
    design["ensemble"] = risk
    # Locked replication. A new truth, prior, noise and perturbations. No
    # recalibration on this second case and no feedback to the primary design.
    second = replace(config, seed=config.seed+1)
    margin = matching["calibration"]["margin_m3_d"]
    replication = experiment(grid, second, controls, calibrate=False, ablate=False)
    replication["seed"] = second.seed
    replication["calibration"] = dict(margin_m3_d=margin,
        **score_interval(replication, margin, controls.total))
    logs = [*matching["logs"], design["history_log"], design["baseline"]["diagnostics"],
            design["optimized"]["diagnostics"], *design["refinement"]["logs"]]
    logs.extend(replication["logs"])
    logs.append(risk["history_log"])
    logs.extend(row["diagnostics"] for check in (risk, risk["refinement"])
                for row in check["plans"].values())
    limits = {key:max(max(log[key]) for log in logs)
              for key in ("oil_error","water_error","sw_max","cfl")}
    limits["sw_min"] = min(min(log["sw_min"]) for log in logs)
    inj, prod = grid.wells()
    field = matching["posterior"]["mean"]
    eor, layers = compare_eor(field), compare_3d(field)
    # Refine the same controls and field. The EOR history restart stays fixed.
    for study, solver, keys in (
            (eor, compare_eor, ("gain_usd","gain_m3","max_cut_gap")),
            (layers, compare_3d, ("gain_rf","gravity_delta_sw"))):
        refined = solver(field, max_dt=study["max_dt_s"]/2)
        study["refinement"] = {key:refined[key] for key in ("max_dt_s",*keys)}
    return dict(version=__version__, polymer_eor=eor,
                late_eor=compare_eor(field,start_day=900.), multilayer_3d=layers,
                grid=asdict(grid), fluid=asdict(Corey()), config={**asdict(config), "alpha":matching["alpha"]},
                v2_baseline=json.loads((ROOT/"results"/"v2_baseline.json").read_bytes()),
                conversion=dict(day_s=DAY, md_m2=MD, mpa_pa=MPA), rates=asdict(controls),
                injector_ids=inj, producer_ids=prod, validation=validation, l1_order=order,
                limits_2d=limits, matching=matching, replication=replication, design=design, dpi=300,
                software=dict(python=sys.version.split()[0], numpy=np.__version__))


def encode(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    start = perf_counter()
    from resflow.visualization import render, mpl
    from resflow.reporting import publish
    archive = ROOT/"results"/"summary.json"
    archive.parent.mkdir(exist_ok=True)
    data = compute()
    data["software"]["matplotlib"] = mpl.__version__
    archive.write_text(json.dumps(data, default=encode, ensure_ascii=False,
                                  allow_nan=False, indent=2), encoding="utf-8")
    saved = json.loads(archive.read_text(encoding="utf-8"))
    paths = render(saved, ROOT/"docs"/"figures")
    publish(saved, paths, ROOT)
    m, d = saved["matching"], saved["design"]
    print(f"ResFlow-ESMDA | L1 order {saved['l1_order']:.3f} | 2D {saved['limits_2d']}")
    print(f"History normalized MSE {m['mismatch'][0]:.3f} -> {m['mismatch'][-1]:.3f}")
    for label in ("prior","posterior"):
        a = m[label]
        print(f"{label:10} log-k RMSE {a['log_rmse']:.4f}  R {a['corr']:.4f}  "
              f"blind oil RMSE {a['blind_oil_rmse']:.3f} m3/d  coverage {a['blind_coverage']:.1%}")
    print(f"Incremental NPV USD {d['gain_usd']:,.0f}, RF +{100*d['gain_rf']:.4f} pp, "
          f"refined NPV gain USD {d['refinement']['gain_usd']:,.0f}")
    print(f"History-calibrated blind interval coverage {m['calibration']['blind_coverage']:.1%}")
    risk = d["ensemble"]
    for check in (risk,risk["refinement"]):
        for label, row in check["plans"].items():
            x = row["metrics"]
            print(f"{check['max_dt_s']/saved['conversion']['day_s']:g} d {label:14} "
                  f"USD mean {x['mean_usd']:,.0f}, median {x['median_usd']:,.0f}, "
                  f"P10 {x['p10_usd']:,.0f}, CVaR {x['cvar_usd']:,.0f}, positive {x['positive_share']:.1%}")
    e, z = saved["polymer_eor"], saved["multilayer_3d"]
    print(f"v{saved['version']} | Polymer +{e['gain_m3']:,.1f} m3, {e['gain_t_t']:.2f} t/t, "
          f"incremental USD {e['gain_usd']:,.0f} | 3D RF change {100*z['gain_rf']:+.3f} pp")
    print(f"Saved {archive.name}, {len(paths)} figures, HTML and Markdown in {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
