"""Physical regression checks. Re-run the twin experiment once, without saved fixtures."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")

import unittest
from dataclasses import replace
from pathlib import Path
import tomllib

import numpy as np

from resflow import DAY, MD, MPA
from resflow.fluid_rock import Corey, solve_buckley_leverett_analytical
from resflow.simulator import Grid, Controls, line_flood, simulate, well_index
from resflow.history_matching import (Experiment, assimilate, check_alpha, draw_fields,
                                      experiment, gaspari_cohn, truncated_inverse)
from resflow.optimization import Constraints, Economics, cashflow, optimize, stress_test
from resflow.history_matching import History, adaptive_alpha, geometric_alpha, rolling_calibration
from resflow.optimization import robust_optimize, risk_metrics


class Physics(unittest.TestCase):
    def test_pressure_drops_and_injector_sign_at_startup(self):
        g = Grid()
        k = MD*np.linspace(85, 370, g.n)
        inj, prod = g.wells()
        ctrl = Controls.balanced()
        run = simulate(k,[DAY],g,ctrl)
        p = run.state[0][0]
        pi = well_index(k,g)*Corey().mobility(g.swi)[0]
        np.testing.assert_allclose((run.injector_bhp[0,0]-p[inj])*pi[inj],ctrl.injection)
        np.testing.assert_allclose((p[prod]-run.bhp[0,0])*pi[prod],ctrl.total/len(prod))

    def test_block_solver_matches_dense_both_well_types(self):
        g = Grid(nx=9, ny=7)
        k = np.exp(draw_fields(g, Experiment(members=5))[1])*MD
        times = np.array([1, 10, 30])*DAY
        batch = simulate(k, times, g, max_dt=DAY)
        for i, field in enumerate(k):
            ref = simulate(field, times, g, max_dt=DAY)
            for name in ("oil","water","bhp","injector_bhp"):
                np.testing.assert_allclose(getattr(batch,name)[i],getattr(ref,name)[0],rtol=1e-10)
            for key,value in ref.limits.items():
                self.assertAlmostEqual(batch.member_limits[key][i]/value, 1., places=10)

    def test_producer_budget_and_conflicting_modes(self):
        k = np.full(Grid().n, 150*MD)
        c = Controls.balanced()
        for bad in (replace(c, production=np.ones(5)/DAY),
                    replace(c, production=np.full(5,54/DAY),drawdown=np.ones(5)*MPA)):
            with self.assertRaises(ValueError):
                simulate(k,[DAY],controls=bad)

    def test_corey_endpoints(self):
        f = Corey()
        x = [f.swc,1-f.sor]
        np.testing.assert_allclose(f.kro(x),[f.kro_end,0])
        np.testing.assert_allclose(f.krw(x),[0,f.krw_end])
        np.testing.assert_allclose(f.fw(x),[0,1])
        np.testing.assert_allclose(f.capillary_pressure(x),[f.pc_scale,0])

    def test_fractional_derivative_and_cfl_bound(self):
        f = Corey()
        s = np.linspace(f.swc+.001,1-f.sor-.001,301)
        np.testing.assert_allclose(f.dfw(s),(f.fw(s+1e-6)-f.fw(s-1e-6))/2e-6,atol=1e-8)
        self.assertLessEqual(f.dfw(s).max(),f.slope_bound)

    def test_welge_tangent_and_fan(self):
        f = Corey(krw_end=1,kro_end=1,mu_w=.001,mu_o=.001)
        v, t, phi = 1e-6, 70*DAY, .2
        x = np.array([0.,20.,200.])
        sf,vs,sw = solve_buckley_leverett_analytical(x,t,v,phi,f)
        self.assertAlmostEqual(sf,f.swc+f.span/np.sqrt(2))
        self.assertAlmostEqual(vs*phi/v, f.fw(sf)/(sf-f.swc))
        self.assertAlmostEqual(f.dfw(sw[1]),x[1]*phi/(v*t))
        self.assertAlmostEqual(sw[0],1-f.sor)
        self.assertEqual(sw[-1],f.swc)

    def test_grid_refinement_and_shock_location(self):
        cases = [line_flood(n) for n in (50,100,200,400)]
        self.assertTrue(np.all(np.diff([r["l1"] for r in cases])<0))
        fine = cases[-1]
        self.assertLess(fine["l1"],.005)
        idx = np.flatnonzero(fine["sw"]>(fine["swf"]+Corey().swc)/2)[-1]
        self.assertLess(abs(fine["x_m"][idx]-fine["front_m"]),2.)
        for row in cases:
            for key in ("oil_error","water_error"):
                self.assertLess(max(row["diagnostics"][key]),1e-9)

    def test_peaceman_symmetry(self):
        g = Grid()
        k = np.full(g.n,170*MD)
        r = simulate(k,np.arange(30,301,30)*DAY,g)
        self.assertAlmostEqual(well_index(2*k[0],g)/well_index(k[0],g),2)
        for state in r.state:
            field = state.reshape(g.ny,g.nx)
            np.testing.assert_allclose(field,np.rot90(field),rtol=1e-10)
        np.testing.assert_allclose(r.bhp[0,:,0],r.bhp[0,:,-1],rtol=1e-10)

    def test_rectangular_storage_and_independent_phase_inventory(self):
        g = Grid(nx=9,ny=7,dx=52,dy=31)
        k = MD*np.geomspace(70,500,g.n)
        t = 60*DAY
        c = Controls(np.full(4,69/DAY),total=270/DAY)
        r = simulate(k,[t],g,c)
        p,sw = r.state
        pv = g.pv*(1+g.ct*(p-g.p0))
        self.assertAlmostEqual(pv.sum()-g.n*g.pv,t*(c.injection.sum()-c.total),places=6)
        self.assertAlmostEqual((pv*sw).sum()-g.n*g.pv*g.swi,
                               t*(c.injection.sum()-r.water.sum()),places=6)
        self.assertAlmostEqual((pv*(1-sw)).sum()-g.n*g.pv*(1-g.swi),-t*r.oil.sum(),places=6)

    def test_21_by_21_channel_flood(self):
        grid = Grid(nx=21,ny=21)
        truth,_,_ = draw_fields(grid,Experiment())
        result = simulate(np.exp(truth)*MD,[90*DAY,360*DAY],grid)
        self.assertEqual(result.state[1].shape,(1,441))
        self.assertGreater(np.ptp(result.bhp),0)
        for phase in ("oil_error","water_error"):
            self.assertLess(max(result.diagnostics[phase]),1e-4)

    def test_restart_equivalence(self):
        k = MD*np.linspace(60,260,Grid().n)
        a = simulate(k,[90*DAY,210*DAY])
        h = simulate(k,[90*DAY])
        b = simulate(k,[120*DAY],initial=h.state)
        np.testing.assert_allclose(a.state,b.state,rtol=1e-11)
        np.testing.assert_allclose(a.oil[:,-1],b.oil[:,-1])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate(np.ones(Grid().n)*MD,[DAY,DAY])
        with self.assertRaises(ValueError):
            simulate(np.ones(Grid().n)*MD,[DAY],cfl=1.2)
        with self.assertRaises(ValueError):
            Corey(swc=.6,sor=.5)


class AssimilationMath(unittest.TestCase):
    def test_adaptive_geometric_precision(self):
        for mse in (0., 3., 36., 1e5):
            a = np.array(adaptive_alpha(4,mse))
            self.assertTrue(np.all(np.diff(a)<0))
            np.testing.assert_allclose(a[1:]/a[:-1], a[1]/a[0])
            self.assertAlmostEqual((1/a).sum(),1.,places=13)
        self.assertGreater(adaptive_alpha(4,36.)[0], adaptive_alpha(4,3.)[0])
        for ratio in (0.,1.,np.nan):
            with self.assertRaises(ValueError):
                geometric_alpha(4,ratio)

    def test_reject_same_length_future_and_nonfinite_bhp(self):
        g,c = Grid(),Experiment()
        _,prior,_ = draw_fields(g,c)
        t = c.history_times()
        data = History(t,np.zeros((len(t),5,3)),np.zeros((len(t),4)),np.zeros(len(t)))
        for bad in (replace(data,times_s=np.r_[t[:-1],c.history_s+DAY]),
                    replace(data,injector_bhp=np.full((len(t),4),np.nan)),
                    replace(data,field_oil=np.ones(len(t)+1))):
            for method in (assimilate,rolling_calibration):
                with self.assertRaises(ValueError):
                    method(prior,bad,g,c,Controls.balanced())

    def test_forecast_horizon_cannot_change_posterior(self):
        cfg = Experiment(members=8,history_s=90*DAY,future_s=30*DAY)
        def fit(duration):
            return experiment(Grid(nx=7,ny=7),replace(cfg,future_s=duration),ablate=False)
        a,b = fit(30*DAY),fit(60*DAY)
        np.testing.assert_array_equal(a["posterior"]["log_members"],b["posterior"]["log_members"])
        np.testing.assert_array_equal(a["alpha"],b["alpha"])
        self.assertEqual(a["calibration"]["rows"],b["calibration"]["rows"])
        self.assertEqual(a["calibration"]["margin_m3_d"],b["calibration"]["margin_m3_d"])

    def test_independent_replication_uses_frozen_margin(self):
        saved = archive()
        primary, other = saved["matching"],saved["replication"]
        self.assertEqual(saved["config"]["seed"]+1,other["seed"])
        self.assertNotEqual(primary["truth"],other["truth"])
        self.assertNotEqual(primary["prior"]["log_members"],other["prior"]["log_members"])
        for trial in (primary,other):
            self.assertNotIn(trial["truth"],trial["prior"]["log_members"])
        self.assertEqual(primary["calibration"]["margin_m3_d"],other["calibration"]["margin_m3_d"])
        raw = np.asarray(other["posterior"]["quantiles"])[:,other["history_rows"]:,0]
        np.testing.assert_allclose(raw[0]-primary["calibration"]["margin_m3_d"],
                                   other["calibration"]["lower_m3_d"])

    def test_alpha_normalization(self):
        check_alpha(Experiment().alpha)
        for bad in ((2,3), (-1,.5), (0,1)):
            with self.assertRaises(ValueError):
                check_alpha(bad)

    def test_gaspari_cohn_support(self):
        x = np.linspace(0,3,301)
        y = gaspari_cohn(x,1.)
        np.testing.assert_allclose(y[[0,100,200,300]],[1,5/24,0,0],atol=1e-13)
        self.assertTrue(np.all(np.diff(y) <= 1e-12))

    def test_svd_cutoff(self):
        np.testing.assert_allclose(truncated_inverse(np.diag([2.,1e-13,0]),1e-8),
                                   np.diag([.5,0,0]))

    def test_truth_is_independent_of_ensemble_size(self):
        g, cfg = Grid(), Experiment()
        truth,prior,_ = draw_fields(g,cfg)
        other,smaller,_ = draw_fields(g,replace(cfg,members=10))
        np.testing.assert_array_equal(truth,other)
        np.testing.assert_allclose(prior[:10],smaller)
        self.assertTrue(np.all(np.linalg.norm(prior-truth,axis=1)>0))

    def test_reject_future_data(self):
        g, cfg = Grid(), Experiment()
        _,prior,_ = draw_fields(g,cfg)
        observed = np.zeros((len(cfg.times(cfg.history_s))+1,5,3))
        with self.assertRaises(ValueError):
            assimilate(prior,observed,g,cfg,Controls.balanced())


class TwinExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = experiment(calibrate=False)
        cls.d = optimize(cls.m["posterior"]["mean"])

    def test_each_phase_balance(self):
        for log in self.m["logs"]+[self.d[key]["diagnostics"] for key in ("baseline","optimized")]:
            for key in ("water_error","oil_error"):
                self.assertEqual(len(log[key]),len(log["dt_s"]))
                self.assertLess(max(log[key]),1e-4)

    def test_pressure_ablation_and_spread(self):
        m = self.m
        self.assertEqual(m["observation_count"],m["history_rows"]*(5*3+4+1))
        self.assertTrue(np.all(np.ptp(m["noisy_injector_bhp_pa"],axis=0)>0))
        self.assertGreater(m["posterior"]["mean_std"],.5*m["prior"]["mean_std"])
        for mode in ("none","producers"):
            self.assertLess(m["posterior"]["log_rmse"],m["ablation"][mode]["log_rmse"])
            self.assertGreater(m["posterior"]["corr"],m["ablation"][mode]["corr"])
        self.assertLess(m["posterior"]["log_rmse"],.9*m["prior"]["log_rmse"])
        self.assertTrue(np.all(np.diff(m["mismatch"])<0))

    def test_historical_interval_rebuilt_from_scores(self):
        saved = archive()
        cal = saved["matching"]["calibration"]
        grouped = {}
        for row in cal["rows"]:
            self.assertLess(row["start_s"],row["end_s"])
            self.assertLessEqual(row["end_s"],Experiment().history_s)
            grouped.setdefault(row["start_s"],[]).append(max(row["low"]-row["meter"],row["meter"]-row["high"]))
        scores = sorted(map(max,grouped.values()))
        margin = scores[int(np.ceil(.8*(len(scores)+1)))-1]
        self.assertAlmostEqual(margin,cal["margin_m3_d"])
        m = self.m
        h = m["history_rows"]
        raw = m["posterior"]["quantiles"][:,h:,0]
        truth = m["reference"][h:,0]
        covered = (raw[0]-margin <= truth) & (truth <= raw[2]+margin)
        self.assertAlmostEqual(covered.mean(),cal["blind_coverage"])
        self.assertGreater(covered.mean(),saved["v2_baseline"]["posterior"]["blind_coverage"])

    def test_complete_ensemble_optimization_and_refinement(self):
        members = self.m["posterior"]["log_members"]
        with self.assertRaises(ValueError):
            robust_optimize(members[1:], self.d)
        r = robust_optimize(members,self.d)
        self.assertEqual(r["members"],len(members))
        self.assertEqual(r["max_dt_s"],2*r["refinement"]["max_dt_s"])
        feasible = []
        for trial in r["candidates"]:
            self.assertEqual(len(trial["gains_usd"]),len(members))
            gain = np.sort(trial["gains_usd"])
            expected = (1-r["risk_weight"])*gain.mean()+r["risk_weight"]*gain[:4].mean()
            self.assertAlmostEqual(trial["metrics"]["objective_usd"],expected)
            if trial["feasible"]:
                feasible.append(trial["metrics"]["objective_usd"])
        self.assertAlmostEqual(max(feasible),r["plans"]["robust"]["metrics"]["objective_usd"])
        for group in (r,r["refinement"]):
            plans = group["plans"]
            for name,row in plans.items():
                self.assertTrue(row["feasible"])
                self.assertEqual(len(row["member_limits"]),len(members))
                self.assertTrue(all(Constraints().accepts(x) for x in row["member_limits"]))
                self.assertAlmostEqual(sum(row["injection_m3_d"]),Controls.balanced().total*DAY)
                self.assertGreaterEqual(min(row["injection_m3_d"]),Constraints().min_injection*DAY)
                self.assertLessEqual(max(row["injection_m3_d"]),Constraints().max_injection*DAY)
                if row["production_m3_d"] is not None:
                    self.assertAlmostEqual(sum(row["production_m3_d"]),Controls.balanced().total*DAY)
                for field in ("injection_m3_d","target_dd_mpa","production_m3_d"):
                    if row[field] is not None:
                        np.testing.assert_allclose(row[field],r["plans"][name][field])
                cash = row["discounted_usd"].sum(1)-Economics().capex
                gains = cash-plans["balanced"]["npv_usd"]
                x = row["metrics"]
                self.assertAlmostEqual(x["mean_usd"],gains.mean())
                self.assertAlmostEqual(x["median_usd"],np.median(gains))
                self.assertAlmostEqual(x["p10_usd"],np.percentile(gains,10))
                self.assertAlmostEqual(x["cvar_usd"],np.sort(gains)[:4].mean())
                self.assertEqual(x["positive_share"],np.mean(gains>0))
            for key in ("mean_usd","p10_usd","cvar_usd","positive_share"):
                self.assertGreater(plans["robust"]["metrics"][key],plans["deterministic"]["metrics"][key])
        gains = [g["plans"]["robust"]["metrics"]["mean_usd"] for g in (r,r["refinement"])]
        self.assertLess(abs(gains[1]/gains[0]-1),.02)

    def test_cfl_and_bounds(self):
        for log in self.m["logs"]:
            self.assertLessEqual(max(log["cfl"]),.82+1e-9)
            self.assertGreaterEqual(min(log["sw_min"]),Corey().swc)
            self.assertLessEqual(max(log["sw_max"]),1-Corey().sor)
            self.assertGreater(min(log["dt_s"]),0)
            self.assertGreater(np.ptp(log["dt_s"]),0)

    def test_esmda_misfit_and_field(self):
        scores = self.m["mismatch"]
        self.assertLess(scores[-1],scores[0])
        p,q = self.m["prior"],self.m["posterior"]
        self.assertLess(q["log_rmse"],p["log_rmse"])
        self.assertGreater(q["corr"],p["corr"])
        self.assertLess(q["mean_std"],p["mean_std"])

    def test_blind_forecast_and_band_order(self):
        m = self.m
        h = m["history_rows"]
        self.assertEqual(len(m["noisy_wells_si"]),h)
        self.assertGreater(m["time_days"][h]*DAY,Experiment().history_s)
        for name in ("prior","posterior"):
            self.assertTrue(np.all(np.diff(m[name]["quantiles"],axis=0)>=0))
        for key in ("blind_oil_rmse","blind_cut_rmse","blind_well_rmse"):
            self.assertLess(m["posterior"][key],m["prior"][key])

    def test_control_feasibility(self):
        c = Constraints()
        best = self.d["optimized"]
        qi = best["injection_m3_d"]/DAY
        self.assertAlmostEqual(qi.sum()/Controls.balanced().total,c.voidage_ratio)
        self.assertGreaterEqual(qi.min(),c.min_injection)
        self.assertLessEqual(qi.max(),c.max_injection)
        self.assertTrue(c.accepts(best["limits"]))
        self.assertGreater(np.ptp(qi),0)
        self.assertIsNotNone(best["target_dd_mpa"])

    def test_npv_and_recovery_after_refinement(self):
        self.assertTrue(np.all(np.diff(self.d["trace_usd"])>=0))
        for case in (self.d,self.d["refinement"]):
            self.assertGreater(case["gain_usd"],0)
            self.assertGreater(case["gain_rf"],0)
        self.assertLess(self.d["optimized"]["mean_cut"],self.d["baseline"]["mean_cut"])

    def test_posterior_risk_keeps_controls_frozen(self):
        members = self.m["posterior"]["log_members"]
        before = self.d["optimized"]["injection_m3_d"].copy()
        risk = stress_test(members,self.d)
        np.testing.assert_array_equal(before,self.d["optimized"]["injection_m3_d"])
        self.assertEqual(len(risk["cases"]),len(members))
        valid = [r for r in risk["cases"] if r["baseline"]["feasible"] and r["optimized"]["feasible"]]
        self.assertEqual(len(valid),risk["feasible_pairs"])
        increments = [r["optimized"]["npv_usd"]-r["baseline"]["npv_usd"] for r in valid]
        self.assertAlmostEqual(np.median(increments),risk["gain_quantiles_usd"][1])
        self.assertAlmostEqual(np.mean(np.array(increments)>0),risk["positive_share"])

    def test_tornado_signs(self):
        rows = self.d["sensitivity"]
        self.assertEqual(len(rows),4)
        for row in rows:
            self.assertEqual(row["high_usd"]>row["low_usd"], row["parameter"]=="oil_price")


class Cashflow(unittest.TestCase):
    def test_fractional_tail_and_ties(self):
        x = risk_metrics([-12.,0.,3.,6.,8.],risk_weight=.5,tail=.3)
        self.assertEqual(x["cvar_usd"],-8.)
        self.assertEqual(x["positive_share"],.6)
        self.assertAlmostEqual(x["objective_usd"],(.5*(-8.+1.)))
        for values in ([],[float("inf")]):
            with self.assertRaises(ValueError):
                risk_metrics(values)

    def test_discounted_annuity(self):
        e = Economics(100,4,10,365,1000,.10)
        result = cashflow(np.array([2,2])/DAY,np.ones(2)/DAY,3/DAY,
                          np.array([365,730])*DAY,e)
        net = (200-10-12-1)*365
        self.assertAlmostEqual(result["npv_usd"],net*(1/1.1+1/1.1**2)-1000)


class ChemicalFlood(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from resflow.polymer_eor import compare_eor
        cls.log = np.array(archive()["matching"]["posterior"]["mean"])
        cls.case = compare_eor(cls.log)

    def test_three_component_balance_and_exact_slug(self):
        e = self.case
        b = e["polymer"]
        for name in ("oil_error","water_error","polymer_error"):
            self.assertLess(max(b["diagnostics"][name]),1e-4)
        injected, produced, free, ads = b["inventory_kg"].T
        np.testing.assert_allclose(injected, produced+free+ads, rtol=1e-10)
        self.assertGreater(ads[-1],0)
        self.assertGreater(free[-1],0)
        self.assertAlmostEqual(injected[-1],Grid().pv*Grid().n*.35*1.5)
        self.assertTrue(np.all(b["dose_kg"][e["time_days"]>e["stop_day"]]==0))

    def test_zero_concentration_matches_original_impes(self):
        from resflow.polymer_eor import transport
        k = MD*np.exp(self.log)
        init = simulate(k,[360*DAY]).state
        t = np.arange(30,361,30)*DAY
        base = simulate(k,t,initial=init,max_dt=5*DAY)
        run = transport(k,t,init,0.,t[4])
        np.testing.assert_allclose(run["so"],1-base.state[1][0],atol=1e-11)
        np.testing.assert_allclose(run["oil_m3_d"],base.oil[0].sum(1)*DAY)
        np.testing.assert_array_equal(run["inventory_kg"],0)

    def test_rebuild_final_mass_from_cell_concentrations(self):
        g = Grid()
        e = self.case
        b, model = e["polymer"], e["model"]
        c = b["final_ppm"]/1000
        rock = (1-g.phi)*g.dx*g.dy*g.h*model["rock_kg_m3"]
        ads = rock*model["capacity_kg_kg"]*c/(c+model["half_kg_m3"])
        free = (1-model["ipv"])*c*(1-b["so"])*b["final_pv_m3"]
        np.testing.assert_allclose([free.sum(),ads.sum()],b["inventory_kg"][-1,2:],rtol=1e-11)
        initial = simulate(np.exp(self.log)*MD,np.arange(30,361,30)*DAY).state
        pv = g.pv*(1+g.ct*(initial[0]-g.p0))
        for case in (e["water"],b):
            remaining = case["final_pv_m3"]*case["so"]
            self.assertAlmostEqual((pv*(1-initial[1])).sum()-remaining.sum(),case["oil_m3"],places=6)

    def test_ipvolume_advances_unsorbed_front(self):
        from resflow.polymer_eor import Polymer, compare_eor
        # Disable viscosity and resistance to isolate the storage effect.
        model = Polymer(rrf=1.,capacity_kg_kg=0,flory=(0.,0.,0.))
        def produced(ipv):
            e = compare_eor(self.log,model=replace(model,ipv=ipv))
            return e["polymer"]["inventory_kg"][-1,1]
        self.assertGreater(produced(.15),produced(0))

    def test_adsorption_delays_production(self):
        from resflow.polymer_eor import Polymer, compare_eor
        none = compare_eor(self.log,model=Polymer(capacity_kg_kg=0))
        j = np.searchsorted(self.case["time_days"],self.case["stop_day"])
        self.assertLess(self.case["polymer"]["inventory_kg"][j,1],
                        none["polymer"]["inventory_kg"][j,1])
        self.assertEqual(none["polymer"]["inventory_kg"][-1,3],0)

    def test_shear_mixing_and_resistance(self):
        from resflow.polymer_eor import Polymer
        model = Polymer()
        self.assertGreater(model.viscosity_ratio(1.,0.),model.viscosity_ratio(1.,100.))
        self.assertEqual(model.viscosity_ratio(0.,10.),1)
        args = Corey(),np.array([.55]),np.array([.6]),np.array([1.]),1.,1.5
        w = model.mobility(*args)[1]
        self.assertLess(w,replace(model,rrf=1.).mobility(*args)[1])
        self.assertFalse(np.allclose(w,replace(model,omega=0.).mobility(*args)[1]))

    def test_discounted_increment_and_price_slope(self):
        d = self.case
        self.assertGreater(d["gain_m3"],0)
        self.assertLess(d["mobility_polymer"],d["mobility_water"])
        self.assertGreater(d["polymer"]["sweep"],d["water"]["sweep"])
        dt = np.diff(np.r_[d["start_day"],d["time_days"]])
        net = (d["water"]["water_cut"]-d["polymer"]["water_cut"])*dt*d["rate_m3_d"]
        net *= d["oil_usd_bbl"]*d["bbl_m3"]+d["water_usd_m3"]
        factors = (1+d["discount"])**(-np.cumsum(dt)/365)
        expected = (net-d["polymer"]["dose_kg"]*d["polymer_usd_kg"])@factors-d["capex_usd"]
        self.assertAlmostEqual(expected,d["gain_usd"],places=5)
        np.testing.assert_allclose(np.diff(d["npvs_usd"])/np.diff(d["prices"]),
                                   -d["polymer"]["dose_kg"]@factors)

    def test_late_funnel_rebounds(self):
        from resflow.polymer_eor import compare_eor
        late = compare_eor(self.log,start_day=900.)
        self.assertGreater(late["cut_drop"],.01)
        i = np.searchsorted(late["time_days"],late["trough_day"])
        self.assertGreater(late["polymer"]["water_cut"][-1],late["polymer"]["water_cut"][i])


def archive():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parents[1]/"results"/"summary.json").read_bytes())


class LayerFlow(unittest.TestCase):
    def test_zero_vertical_faces_match_independent_2d(self):
        from resflow.multilayer_3d import simulate_3d
        g = Grid(nx=7,ny=7)
        k = np.outer([.5,1.,2.],np.linspace(90,300,g.n))*MD
        split = np.array([.25,.35,.4])
        times = np.array([60,150])*DAY
        run = simulate_3d(k,times,0,split,0,g)
        for i, share in enumerate(split):
            ref = simulate(k[i],times,g,Controls.balanced(share*540/DAY),max_dt=5*DAY)
            np.testing.assert_allclose(run["sw"][i].ravel(),ref.state[1][0],atol=1e-10)
            self.assertAlmostEqual(run["oil_m3"][i],ref.oil[0].sum(1)@np.diff(np.r_[0,times]),places=6)
        np.testing.assert_array_equal(run["water_down_m3"],0.)

    def test_gravity_underride_in_identical_layers(self):
        from resflow.multilayer_3d import simulate_3d
        g = Grid(nx=7,ny=7)
        k = np.full((3,g.n),200*MD)
        a = simulate_3d(k,[240*DAY],.08,grid=g,gravity=0)
        b = simulate_3d(k,[240*DAY],.08,grid=g)
        self.assertLess(np.ptp(a["mean_sw"]),1e-10)
        self.assertGreater(b["mean_sw"][-1],b["mean_sw"][0]+.005)
        self.assertTrue(np.all(b["water_down_m3"]>0))
        self.assertTrue(np.all(b["oil_down_m3"]<0))


class WorkbenchHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import threading
        from resflow.web_app import Workbench
        cls.server = Workbench(0)
        thread = threading.Thread(target=cls.server.serve_forever,kwargs=dict(poll_interval=.02),daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)
        cls.layers = cls.request("/api/simulate_3d",dict(kv_kh=.025,fractions=[.4,.34,.26]))

    @classmethod
    def request(cls,path,body=None,status=200):
        from http.client import HTTPConnection
        import json
        conn = HTTPConnection(*cls.server.server_address,timeout=20)
        try:
            if body is None:
                conn.request("GET",path)
            else:
                conn.request("POST",path,json.dumps(body),{"Content-Type":"application/json"})
            res = conn.getresponse()
            payload = res.read()
            if res.status != status:
                raise AssertionError((res.status,payload[:200]))
            return payload.decode() if path=="/" else json.loads(payload)
        finally:
            conn.close()

    def test_home_health_and_full_archive(self):
        self.assertIn("simulate_",self.request("/"))
        self.assertEqual(self.request("/api/health"),dict(status="ok",version="2.5.0"))
        self.assertEqual(self.request("/api/summary"),archive())

    def test_ensemble_endpoint_and_controls(self):
        self.assertIn("showRisk",self.request("/"))
        self.assertEqual(self.request("/api/ensemble"),archive()["design"]["ensemble"])

    def test_live_eor(self):
        from resflow.polymer_eor import compare_eor
        params = dict(ppm=1250,slug_pv=.27,oil_usd_bbl=66,polymer_usd_kg=4,discount=.08)
        result = self.request("/api/simulate_eor",params)
        direct = compare_eor(archive()["matching"]["posterior"]["mean"],**params)
        self.assertAlmostEqual(result["gain_usd"],direct["gain_usd"])
        np.testing.assert_allclose(result["polymer"]["oil_m3_d"],direct["polymer"]["oil_m3_d"])
        zero = self.request("/api/simulate_eor",dict(ppm=0))
        self.assertEqual(zero["gain_usd"],0)
        self.assertIsNone(zero["gain_t_t"])

    def test_live_layer_profiles_and_allocation(self):
        z = self.layers
        self.assertEqual(z["kv_kh"],.025)
        a,b = z["commingled"],z["selective"]
        self.assertEqual(np.shape(b["so"]),(3,11,11))
        np.testing.assert_allclose(b["shares"],[.4,.34,.26])
        self.assertGreater(b["total_rf"],a["total_rf"])
        self.assertLess(b["sweep_sd"],a["sweep_sd"])
        self.assertGreater(z["gravity_delta_sw"][2],0)
        self.assertLess(z["gravity_delta_sw"][0],0)

    def test_layer_inventories_include_crossflow(self):
        g = Grid()
        for label in ("commingled","selective","no_gravity"):
            r = self.layers[label]
            pv = g.pv*(1+g.ct*np.array(r["pressure_change_pa"]))
            for key,initial,source in [("water",g.swi,r["injection_m3"]),("oil",1-g.swi,0)]:
                self.assertLess(max(r["diagnostics"][key+"_error"]),1e-4)
                saturation = np.reshape(r["sw" if key=="water" else "so"],pv.shape)
                change = (pv*saturation-g.pv*initial).sum(1)
                into = -np.diff(np.r_[0,r[key+"_down_m3"],0])
                np.testing.assert_allclose(change+np.array(r[key+"_m3"]),source+into,atol=1e-6)

    def test_invalid_requests(self):
        for body in ({"ppm":-1},{"ppm":True},{"slug_pv":1},{"discount":float("nan")},{"bad":1}):
            self.assertIn("error",self.request("/api/simulate_eor",body,400))
        self.request("/api/simulate_3d",{"fractions":[.2,.2,.2]},400)
        self.request("/missing",status=404)


class Packaging(unittest.TestCase):
    def test_six_embedded_300_dpi_figures(self):
        from base64 import b64decode
        import re
        import struct
        docs = Path(__file__).resolve().parents[1]/"docs"
        html = (docs/"resflow_report.html").read_text(encoding="utf8")
        images = re.findall(r'data:image/png;base64,([^"]+)',html)
        files = sorted((docs/"figures").glob("fig*.png"))
        self.assertEqual((len(images),len(files)),(6,6))
        for encoded,path in zip(images,files,strict=True):
            png = path.read_bytes()
            self.assertEqual(b64decode(encoded,validate=True),png)
            x,y,unit = struct.unpack_from(">IIB",png,png.index(b"pHYs")+4)
            self.assertEqual(unit,1)
            self.assertEqual((round(x*.0254),round(y*.0254)),(300,300))

    def test_metadata_and_assets(self):
        from resflow import __version__
        root = Path(__file__).resolve().parents[1]
        doc = tomllib.loads((root/"pyproject.toml").read_text(encoding="utf8"))
        self.assertEqual(doc["project"]["version"],__version__)
        self.assertEqual({s.split(">")[0] for s in doc["project"]["dependencies"]},{"numpy","matplotlib"})
        self.assertIn("workbench.html",doc["tool"]["setuptools"]["package-data"]["resflow"])

    def test_ci_matrix(self):
        workflow = Path(__file__).resolve().parents[1]/".github"/"workflows"/"ci.yml"
        for entry in ('"3.11"','"3.12"',"pip install -e .","python -m unittest discover -s tests -v"):
            self.assertIn(entry,workflow.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
