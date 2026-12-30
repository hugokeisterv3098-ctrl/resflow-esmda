"""Offline engineering plates. All plotted measurements come from the saved archive."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, MUTED, GRID = "#1f1f1f", "#555555", "#d9d9d9"
BLUE, TEAL, RED, GREY = "#004488", "#117733", "#bb5566", "#777777"
HEAT = "RdYlBu_r"
FILES = ("fig1_buckley_leverett_validation.png","fig2_esmda_permeability_inversion.png",
         "fig3_history_matching_forecast.png","fig4_waterflood_npv_optimization.png",
         "fig5_polymer_eor_economics.png","fig6_3d_multilayer_crossflow.png")


def _page(num, title, caption, height=7.8, width=12):
    fig = plt.figure(figsize=(width,height), facecolor="white")
    fig.text(.055,.948, f"Figure {num}. {title}", fontsize=14.5, weight="semibold", color=INK, va="top")
    fig.text(.055,.028,caption,fontsize=8.5,color=MUTED,va="bottom")
    return fig


def _axis(fig, box, title):
    ax = fig.add_axes(box)
    ax.set_title(title, loc="left", pad=8, weight="semibold", fontsize=10.5)
    ax.set_axisbelow(True)
    ax.grid(True, ls=":", color=GRID, lw=.7)
    ax.spines[["top","right"]].set_visible(True)
    return ax


def validation(s):
    rows = s["validation"]
    fine = rows[-1]
    day = s["conversion"]["day_s"]
    fig = _page(1,"Waterflood front   /   analytical benchmark",
                f"Welge shock   |   Swf = {fine['swf']:.4f}     •     speed = {fine['v_shock_m_s']*day:.4f} m/d"
                f"     •     front = {fine['front_m']:.2f} m     •     mean absolute cell-centre error")
    ax = _axis(fig,[.095,.17,.48,.60],f"A    Saturation at {fine['t_s']/day:g} d")
    for row,c in zip(rows,[GREY,"#88abbc",TEAL,BLUE]):
        ax.plot(row["x_m"],row["sw"],color=c,lw=1.9,label=f"IMPES  /  {row['nx']} cells")
    x, y = np.array(fine["x_m"]), np.array(fine["analytical"])
    i = np.searchsorted(x,fine["front_m"])
    ax.plot(np.insert(x,i,[fine["front_m"]]*2), np.insert(y,i,[fine["swf"],y[-1]]),
            ls="--",color=INK,lw=1.6,label="Buckley–Leverett")
    ax.axvline(fine["front_m"],ls=":",color=RED)
    ax.scatter(fine["front_m"],fine["swf"],color=RED,zorder=5)
    ax.annotate("Welge shock", (fine["front_m"],fine["swf"]), xytext=(20,28),
                textcoords="offset points", color=RED, arrowprops=dict(arrowstyle="-",color=RED))
    ax.set(xlabel="Distance  [m]",ylabel="Water saturation  [fraction]",ylim=(.14,.86))
    ax.legend(loc="lower left",bbox_to_anchor=(0,.09))
    n = [v["nx"] for v in rows]
    ax = _axis(fig,[.69,.545,.26,.225],f"B    L1 convergence   /   order {s['l1_order']:.2f}")
    ax.loglog(n,[v["l1"] for v in rows],"-o",color=TEAL,lw=2)
    ax.set_xticks(n,labels=n)
    ax.minorticks_off()
    ax.set_xlabel("Cells")
    ax.set_ylabel("L1 error")
    ax.set_yticks([.003,.005,.01],labels=["0.003","0.005","0.010"])
    ax = _axis(fig,[.69,.17,.26,.215],"C    Peak step balance residual")
    for dx,key,color in ((-.17,"oil",INK),(.17,"water",BLUE)):
        ax.bar(np.arange(len(n))+dx,[max(v["diagnostics"][key+"_error"]) for v in rows],
               width=.32,color=color,label=key.capitalize())
    ax.set_xticks(range(len(n)),labels=n)
    ax.set(xlabel="Cells", ylabel="Relative error")
    ax.set_ylim(0, ax.get_ylim()[1]*1.36)
    ax.legend(loc="upper center", ncol=2)
    return fig


def _map(fig, s, box, title, data, limits, cmap=HEAT, wells=True):
    g = s["grid"]
    ny,nx = g["ny"],g["nx"]
    w,h = nx*g["dx"], ny*g["dy"]
    ax = fig.add_axes(box)
    im = ax.imshow(np.reshape(data,(ny,nx)), origin="lower",extent=(0,w,0,h),
                   cmap=cmap, interpolation="nearest",vmin=limits[0],vmax=limits[1])
    ax.set_title(title,fontsize=10.5,weight="bold",pad=8)
    ax.set_xlabel("Easting  [m]", labelpad=2)
    if wells:
        ax.set_ylabel("Northing  [m]", labelpad=1)
    if wells:
        for key,marker,color in (("injector_ids","^","white"),("producer_ids","o",INK)):
            ids = np.array(s[key])
            ax.scatter((ids%nx+.5)*g["dx"],(ids//nx+.5)*g["dy"],marker=marker,
                       s=32,c=color,edgecolors=INK if color=="white" else "white",lw=.85)
    return im


def _bar(fig, im, box, label):
    cb = fig.colorbar(im,cax=fig.add_axes(box))
    cb.set_label(label, labelpad=8)
    cb.outline.set_visible(False)


def inversion(s):
    m = s["matching"]
    a,b = m["prior"],m["posterior"]
    fig = _page(2,"Permeability   /   joint nine-well BHP",
                "White triangles = injectors    •    Dark circles = producers    •    A–C share one colour scale",
                height=10.6,width=10.6)
    ab = m["ablation"]
    fig.text(.055,.812,f"Log-k RMSE    /    No BHP   {ab['none']['log_rmse']:.4f}     •     "
             f"Producer BHP   {ab['producers']['log_rmse']:.4f}     •     All wells   {b['log_rmse']:.4f}",
             fontsize=9,color=MUTED)
    common = np.array([m["truth"],a["mean"],b["mean"]])
    limits = common.min(),common.max()
    boxes = [[.081,.5,.32,.270],[.50,.5,.32,.270],[.081,.115,.32,.286],[.5,.115,.32,.286]]
    _map(fig,s,boxes[0],"A    Independent truth",common[0],limits)
    im = _map(fig,s,boxes[1],"B    Prior mean",common[1],limits)
    _bar(fig,im,[.836,.51,.016,.25],"ln(k / mD)")
    _map(fig,s,boxes[2],"C    Posterior mean",common[2],limits)
    std = _map(fig,s,boxes[3],"D    Posterior standard deviation",b["std"],
               (0,max(b["std"])),"viridis")
    _bar(fig,std,[.836,.125,.016,.266],"SD of ln(k / mD)")
    fig.text(.055,.845, f"RMSE   {a['log_rmse']:.3f} → {b['log_rmse']:.3f}       |       "
             f"Pearson R   {a['corr']:.3f} → {b['corr']:.3f}       |       "
             f"Mean cell SD reduction   {m['shrinkage']:.1%}",color=TEAL, weight="bold")
    return fig


def forecast(s):
    m = s["matching"]
    t, ref, obs = map(np.array,(m["time_days"],m["reference"],m["field_observed"]))
    h = m["history_rows"]
    cut = t[h-1]
    fig = _page(3,"History match   /   withheld forecast",
                "Bands = pointwise percentiles.   Dots = noisy historical aggregates, including integrated oil.   "
                "Right column = prediction minus truth.",height=9.5)
    cal = m["calibration"]
    fig.text(.055,.859, f"Blind oil coverage    /    v{s['v2_baseline']['version']} raw  "
             f"{s['v2_baseline']['posterior']['blind_coverage']:.1%}     •     "
             f"v{s['version']} raw  {m['posterior']['blind_coverage']:.1%}     •     "
             f"History-calibrated  {cal['blind_coverage']:.1%}   ({cal['blind_width']:.2f} m³/d wide)",
             fontsize=10,color=TEAL,weight="bold")
    handles = [Line2D([],[],color=INK,label="Synthetic truth"),
               Line2D([],[],color=RED,marker="o",ls="",label="Observations"),
               Patch(color=GREY,alpha=.45,label="Prior P10–P90"),
               Patch(color=BLUE,alpha=.35,label="Posterior P10–P90"),
               Line2D([],[],color=BLUE,label="Posterior P50"),
               Line2D([],[],color=GREY,ls="--",label="Prior P50"),
               Line2D([],[],color=TEAL,ls="--",label="Calibrated oil")]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,.818),ncol=7,fontsize=8)
    for j,(title,unit,factor) in enumerate([("A    Oil rate","m³/d",1),("B    Field water cut","%",100),
                                             ("C    Cumulative oil","10³ m³",.001)]):
        y = .607-j*.25
        ax = _axis(fig,[.088,y,.54,.17],title)
        error_unit = "pp" if j == 1 else unit
        right = _axis(fig,[.727,y,.222,.17],f"Blind error   /   {error_unit}")
        ax.axvspan(cut,t[-1],color="#fff3de")
        ax.axvline(cut,ls=":",lw=1.2,color=RED)
        right.axhline(0,color=INK,lw=1)
        if j == 0:
            ax.text(.97,.88,"BLIND",transform=ax.transAxes,color="#955420",ha="right",weight="bold")
        for label,color,ls in (("prior",GREY,"--"),("posterior",BLUE,"-")):
            v = np.array(m[label]["quantiles"])[:,:,j]*factor
            for p,xx,yy in ((ax,t,v),(right,t[h:],v[:,h:]-ref[h:,j]*factor)):
                p.fill_between(xx,yy[0],yy[2],color=color,alpha=.27,lw=0)
                p.plot(xx,yy[1],color=color,ls=ls,lw=1.8)
        if j == 0:
            for key in ("lower_m3_d","upper_m3_d"):
                line = np.asarray(cal[key])
                ax.plot(t[h:],line,color=TEAL,lw=1.4,ls="--")
                right.plot(t[h:],line-ref[h:,0],color=TEAL,lw=1.4,ls="--")
        ax.plot(t,ref[:,j]*factor,color=INK,lw=1.4)
        ax.scatter(t[:h],obs[:,j]*factor,c=RED,s=15,zorder=4,edgecolors="white",linewidths=.35)
        ax.set_ylabel(unit)
        ax.set_xlim(0,t[-1])
        ax.set_xticks(np.linspace(0,t[-1],9))
        right.set_xlim(cut,t[-1])
        right.set_xticks(np.linspace(cut,t[-1],5))
        for p in (ax,right):
            p.yaxis.set_major_locator(MaxNLocator(5))
            if j == 2:
                p.set_xlabel("Elapsed time  [d]")
    return fig


def design(s):
    risk = s["design"]["ensemble"]
    check = risk["refinement"]
    day = s["conversion"]["day_s"]
    plans = check["plans"]
    labels = ["Balanced","Deterministic-Mean","Robust-Ensemble"]
    colors = [GREY, BLUE, TEAL]
    fig = _page(4, "Waterflood economics   /   full posterior",
                "All plans start from each member’s decision state.   •   Positive = strictly above balanced."
                "   •   Gains are in-sample, not field success probabilities.", height=9)
    fig.text(.055,.835, f"{risk['members']} paired realizations      |      "
             f"Mean–CVaR weight  {risk['risk_weight']:.2f}      |      "
             f"Lower tail  {risk['tail']:.0%}      |      Frozen plans at {check['max_dt_s']/day:g} d maximum step",
             color=TEAL,weight="bold")
    ax = _axis(fig,[.091,.42,.452,.33],"A    Incremental NPV by realization")
    values = [np.array(row["gains_usd"])/1000 for row in plans.values()]
    ax.axhline(0, color=RED, lw=1, ls="--")
    ax.boxplot(values, positions=[1,2,3], widths=.36, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#eaf0f4",edgecolor=INK),medianprops=dict(color=INK,lw=2))
    for i,(v,color) in enumerate(zip(values,colors),1):
        # Stable horizontal offsets reveal every realization without artificial y noise.
        jitter = ((np.arange(len(v))*.61803399)%1-.5)*.22
        ax.scatter(i+.23+jitter,v,s=15,color=color,alpha=.73,edgecolors="white",linewidths=.35,zorder=4)
        ax.scatter(i,v.mean(),marker="D",c=RED,edgecolors="white",lw=.6,s=40,zorder=5)
    ax.set_xticks([1,2,3],labels)
    ax.set(xlim=(.6,3.57),ylabel="ΔNPV   [USD thousand]")
    ax.text(0,-.18,"Diamond = mean     /     Box = middle 50%     /     Line = median",
            transform=ax.transAxes,color=MUTED,fontsize=8)
    det,rob = values[1:]
    ax = _axis(fig,[.643,.42,.308,.33],"B    Same member, two decisions")
    low,high = min(det.min(),rob.min()),max(det.max(),rob.max())
    ax.plot([low,high],[low,high],ls=":",color=GREY)
    ax.axhline(0,color=RED,lw=.8)
    ax.axvline(0,color=RED,lw=.8)
    ax.scatter(det,rob,c=np.where(rob>det,TEAL,BLUE),s=32,alpha=.9,edgecolors="white",lw=.6)
    ax.set(xlabel="Deterministic   [USD thousand]",ylabel="Robust   [USD thousand]")
    ax.text(.03,.94,"Above diagonal = robust wins",fontsize=8,color=TEAL,transform=ax.transAxes)
    ax = fig.add_axes([.055,.09,.89,.204])
    ax.axis("off")
    columns = ["C    Policy", "Mean", "Median", "P10", "Tail mean", "Positive", "Mean, coarse"]
    for i,name in enumerate([None,*plans]):
        row = columns
        if name is not None:
            x = plans[name]["metrics"]
            v = risk["plans"][name]["metrics"]["mean_usd"]
            row = [labels[i-1],*[f"{x[k]:,.0f}" for k in ("mean_usd","median_usd","p10_usd","cvar_usd")],
                   f"{x['positive_share']:.1%}", f"{v:,.0f}"]
        y = .94-i*.219
        ax.plot([0,1],[y-.105]*2,transform=ax.transAxes,color=GRID,lw=1)
        for j,(pos,label) in enumerate(zip([0,.30,.43,.55,.69,.82,1],row)):
            ax.text(pos,y,label,transform=ax.transAxes,ha="right" if j else "left",va="center",
                    color=TEAL if i==3 else INK,fontsize=9.5,weight="bold" if i in (0,3) else "normal")
    ax.text(0,.008, f"Table in USD   /   coarse maximum step {risk['max_dt_s']/day:g} d   /   "
            "all other columns use the half-step check",transform=ax.transAxes,fontsize=8,color=MUTED)
    return fig


def polymer(s):
    e, late = s["polymer_eor"], s["late_eor"]
    a, b = e["water"],e["polymer"]
    fig = _page(5,"Polymer flood   /   timing and value",
                f"Maps and economics use day {e['start_day']:g} conversion.   •   "
                f"Oil USD {e['oil_usd_bbl']:g}/bbl    •    CAPEX USD {e['capex_usd']/1e6:.2f} M    •    "
                f"Discount {e['discount']:.0%}    •    Synthetic case",height=9)
    fig.text(.055,.837,f"{e['ppm']:g} ppm    /    {e['slug_pv']:g} PV        "
             f"Incremental oil   {e['gain_m3']:,.0f} m³        Utilization   {e['gain_t_t']:.1f} t oil/t polymer"
             f"        ΔNPV   USD {e['gain_usd']/1e6:.2f} M",color=TEAL,weight="bold")
    for i,case in enumerate((e,late)):
        title = (f"A    Early switch   /   peak gap {100*e['max_cut_gap']:.2f} pp" if not i else
                 f"B    Late switch   /   cut falls {100*late['cut_drop']:.2f} pp")
        ax = _axis(fig,[.085+.47*i,.525,.39,.23],title)
        t = case["time_days"]
        ax.axvspan(case["start_day"],case["stop_day"],color="#fdf0da",label="Slug")
        y,z = [np.array(case[k]["water_cut"])*100 for k in ("water","polymer")]
        ax.fill_between(t,y,z,color=TEAL,alpha=.10)
        ax.plot(t,y,color=BLUE,lw=2,label="Water")
        ax.plot(t,z,color=TEAL,lw=2,label="Polymer")
        if i:
            for key in ("peak_day","trough_day"):
                ax.scatter(case[key],z[t.index(case[key])],color=RED,zorder=4)
        ax.set(xlabel="Elapsed time  [d]",ylabel="Water cut  [%]",xlim=(case["start_day"],t[-1]))
        if not i:
            ax.legend(loc="lower right",ncol=3,fontsize=8)
    im = _map(fig,s,[.06,.145,.21,.28],"C    Slug end",b["slug_end_ppm"],
              (0,max(b["slug_end_ppm"])),"viridis")
    _bar(fig,im,[.28,.15,.01,.27],"Polymer  [ppm]")
    diff = (np.array(a["so"])-b["so"])*100
    span = abs(diff).max()
    im = _map(fig,s,[.388,.145,.21,.28],"D    Final oil reduction",diff,(-span,span),"RdBu_r",False)
    _bar(fig,im,[.608,.15,.01,.27],"Water − polymer  [pp]")
    ax = _axis(fig,[.738,.15,.21,.27],"E    Chemical price")
    ax.plot(e["prices"],np.array(e["npvs_usd"])/1e6,"o-",color=TEAL,lw=2)
    ax.scatter(e["polymer_usd_kg"],e["gain_usd"]/1e6,color=RED,zorder=5,s=60,label="Base price")
    ax.set(xlabel="Polymer  [USD/kg]",ylabel="ΔNPV  [USD million]")
    ax.legend(loc="lower left")
    return fig


def layers(s):
    z,g = s["multilayer_3d"],s["grid"]
    a,b,c = (z[key] for key in ("commingled","selective","no_gravity"))
    fig = _page(6,"Layer allocation   /   vertical exchange",
                f"Day {z['days']:g}   •   Central row, vertical exaggeration   •   Layer recovery by completion"
                f"   •   Sweep proxy: final Sw ≥ {z['sweep_sw']:.2f}   •   Synthetic case",height=9)
    fig.text(.055,.834,f"{g['nx']} × {g['ny']} × {len(z['scales'])}     /     kv/kh = {z['kv_kh']:g}"
             f"        Field recovery   {a['total_rf']:.2%} → {b['total_rf']:.2%}        "
             f"Layer sweep SD   {a['sweep_sd']:.2%} → {b['sweep_sd']:.2%}",color=TEAL,weight="bold")
    labels = ["Top","Middle","Bottom"]
    diff = 100*(np.array(b["sw"])-c["sw"])
    for i,(title,data) in enumerate([("A    Commingled   /   water saturation",a["sw"]),
                                     ("B    Selective   /   water saturation",b["sw"]),
                                     ("C    Selective   /   gravity on − off",diff)]):
        y = .605-i*.245
        ax = fig.add_axes([.09,y,.36,.15])
        section = np.array(data)[:,g["ny"]//2,:]
        v = abs(section).max()
        low,high,cmap = (-v,v,"RdBu") if i==2 else (s["fluid"]["swc"],1-s["fluid"]["sor"],"Blues")
        im = ax.imshow(section,extent=(0,g["nx"]*g["dx"],3,0),aspect="auto",
                       vmin=low,vmax=high,cmap=cmap,interpolation="nearest")
        ax.set_yticks([.5,1.5,2.5],labels)
        ax.set_title(title,weight="bold",fontsize=11,loc="left",pad=8)
        if i==2:
            ax.set_xlabel("Easting  [m]")
        _bar(fig,im,[.46,y,.011,.15],"ΔSw  [pp]" if i==2 else "Sw")
    for i,(key,title) in enumerate([("recovery","D    Recovery by producing layer"),
                                     ("sweep","E    Swept cell fraction")]):
        ax = _axis(fig,[.63,.525-.39*i,.32,.23],title)
        x = np.arange(3)
        for row,dx,col,label in ((a,-.19,BLUE,"Commingled"),(b,.19,TEAL,"Selective")):
            bars = ax.bar(x+dx,np.array(row[key])*100,width=.37,color=col,label=label)
            ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=8)
        ax.set_xticks(x,labels)
        ax.set_ylabel("%")
        ax.set_ylim(0,ax.get_ylim()[1]*1.16)
        if not i:
            ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.5,-.13))
    return fig


def render(data, directory):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    paths = []
    with mpl.rc_context({"font.family":"DejaVu Sans","font.size":9.5,"axes.labelsize":9,
                         "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#333333",
                         "axes.linewidth":0.8,"xtick.color":"#333333","ytick.color":"#333333",
                         "xtick.labelsize":8.5,"ytick.labelsize":8.5,"legend.frameon":True,
                         "legend.facecolor":"white","legend.edgecolor":"#cccccc",
                         "legend.framealpha":0.92,"legend.fontsize":8.5}):
        for plot,name in zip((validation,inversion,forecast,design,polymer,layers),FILES,strict=True):
            fig = plot(data)
            path = directory/name
            fig.savefig(path,dpi=data["dpi"],pil_kwargs={"compress_level":4})
            plt.close(fig)
            paths.append(path)
    return paths
