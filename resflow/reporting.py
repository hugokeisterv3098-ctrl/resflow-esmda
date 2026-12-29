"""Single-source publication of Markdown and a self-contained static HTML report."""
from base64 import b64encode
from html import escape


def _table(rows, html=False):
    if html:
        output = []
        for i, row in enumerate(rows):
            tag = "th" if not i else "td"
            output.append("<tr>" + "".join(f"<{tag}>{escape(v)}</{tag}>" for v in row) + "</tr>")
        return "<div class='scroll'><table>"+"".join(output)+"</table></div>"
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1,"|"+"---|"*len(rows[0]))
    return "\n".join(lines)


def _vector(x):
    return " / ".join(f"{v:.3f}".rstrip("0").rstrip(".") for v in x)


def _ensemble_table(s):
    risk = s["design"]["ensemble"]
    rows = [("方案与步长","期望 ΔNPV","中位数","P10","下尾 CVaR","正收益")]
    labels = ("Balanced","Deterministic-Mean Opt","Robust-Ensemble Opt")
    for study in (risk,risk["refinement"]):
        for label,key in zip(labels,("balanced","deterministic","robust")):
            x = study["plans"][key]["metrics"]
            rows.append((f"{label} · {study['max_dt_s']/s['conversion']['day_s']:g} d",
                         *[f"{x[k]:,.0f}" for k in ("mean_usd","median_usd","p10_usd","cvar_usd")],
                         f"{x['positive_count']}/{risk['members']} ({x['positive_share']:.1%})"))
    return rows


def _versions(s):
    old,m = s["v2_baseline"],s["matching"]
    a,b = old["posterior"],m["posterior"]
    x = old["deterministic"]
    y = s["design"]["ensemble"]["refinement"]["plans"]["robust"]["metrics"]
    return [("合成算例",f"v{old['version']}",f"v{s['version']}"),
            ("后验场 RMSE", f"{a['log_rmse']:.4f}", f"{b['log_rmse']:.4f}"),
            ("后验场 Pearson R", f"{a['corr']:.4f}", f"{b['corr']:.4f}"),
            ("盲测日产油 RMSE（m³/d）", f"{a['blind_oil_rmse']:.3f}",f"{b['blind_oil_rmse']:.3f}"),
            ("原始 P10–P90 覆盖", f"{a['blind_coverage']:.1%}",f"{b['blind_coverage']:.1%}"),
            ("滚动校准带覆盖", "未计算",f"{m['calibration']['blind_coverage']:.1%}"),
            ("版本主方案 · 半步长", "均值场优化","鲁棒集合优化"),
            *[(name,f"{x[key]:,.0f}",f"{y[key]:,.0f}") for name,key in (
                ("期望 ΔNPV（USD）","mean_usd"),("中位数（USD）","median_usd"),
                ("P10（USD）","p10_usd"),("下尾 CVaR（USD）","cvar_usd"))],
            ("正收益占比", f"{x['positive_share']:.1%}",f"{y['positive_share']:.1%}")]


def _data(s):
    m,d,g,c = s["matching"],s["design"],s["grid"],s["config"]
    a,b = m["prior"],m["posterior"]
    u,v = d["baseline"],d["optimized"]
    l = s["limits_2d"]
    fine = s["validation"][-1]
    day,mpa = s["conversion"]["day_s"],s["conversion"]["mpa_pa"]
    h,end = c["history_s"]/day, (c["history_s"]+c["future_s"])/day
    inv = [("指标","先验","ES-MDA 后验"),
           ("历史标准化均方失配",f"{m['mismatch'][0]:.4f}",f"{m['mismatch'][-1]:.4f}"),
           ("ln(k/mD) 场均值 RMSE",f"{a['log_rmse']:.4f}",f"{b['log_rmse']:.4f}"),
           ("场均值 Pearson R",f"{a['corr']:.4f}",f"{b['corr']:.4f}"),
           ("网格标准差的空间均值",f"{a['mean_std']:.4f}",f"{b['mean_std']:.4f}"),
           ("盲测 P50 日产油 RMSE（m³/d）",f"{a['blind_oil_rmse']:.3f}",f"{b['blind_oil_rmse']:.3f}"),
           ("盲测 P50 含水率 RMSE（百分点）",f"{100*a['blind_cut_rmse']:.3f}",f"{100*b['blind_cut_rmse']:.3f}"),
           ("盲测分井三通道标准化 RMSE",f"{a['blind_well_rmse']:.3f}",f"{b['blind_well_rmse']:.3f}"),
           ("盲测油量 P10–P90 平均宽度（m³/d）",f"{a['blind_width']:.3f}",f"{b['blind_width']:.3f}"),
           ("盲测油量 P10–P90 真值覆盖率",f"{a['blind_coverage']:.1%}",f"{b['blind_coverage']:.1%}")]
    schemes = [("方案指标","均衡","优化"),
               ("西 / 东 / 南 / 北注水（m³/d）",_vector(u["injection_m3_d"]),_vector(v["injection_m3_d"])),
               ("未来产油（m³）",f"{u['oil_m3']:,.1f}",f"{v['oil_m3']:,.1f}"),
               ("未来产水（m³）",f"{u['water_m3']:,.1f}",f"{v['water_m3']:,.1f}"),
               ("累计采出程度",f"{u['recovery']:.4%}",f"{v['recovery']:.4%}"),
               ("未来体积加权含水率",f"{u['mean_cut']:.3%}",f"{v['mean_cut']:.3%}"),
               ("末期含水率",f"{u['water_cut']:.3%}",f"{v['water_cut']:.3%}"),
               ("决策日 NPV（USD）",f"{u['npv_usd']:,.0f}",f"{v['npv_usd']:,.0f}"),
               ("井底压力范围（MPa）",*[f"{x['limits']['min_bhp_pa']/mpa:.2f}–{x['limits']['max_bhp_pa']/mpa:.2f}" for x in (u,v)])]
    checks = [("网格数","Sw 平均绝对误差","油相最大相对残差","水相最大相对残差")]
    for row in s["validation"]:
        log = row["diagnostics"]
        checks.append((str(row["nx"]),f"{row['l1']:.6f}",f"{max(log['oil_error']):.2e}",f"{max(log['water_error']):.2e}"))
    text = {}
    text["case"] = (f"{g['nx']} × {g['ny']} 网格，每格 {g['dx']:g} × {g['dy']:g} × {g['h']:g} m，"
                    f"孔隙度 {g['phi']:.0%}，初始压力 {g['p0']/mpa:g} MPa，初始含水饱和度 {g['swi']:.0%}。"
                    f"四注五采组合五点井网，历史总注水和总采液均为 {s['rates']['total']*day:g} m³/d，"
                    f"开井第 {c['startup_s']/day:g} 天及其后每逢 {c['monitor_s']/day:g} 天的整倍数监测，未来每 {c['report_s']/day:g} 天报告一次。历史期 (0, {h:g}] 天，盲测期 ({h:g}, {end:g}] 天。")
    text["validation"] = (f"长度 {fine['length_m']:g} m，达西速度 {fine['velocity_m_s']*day:g} m/d，"
                          f"第 {fine['t_s']/day:g} 天 Welge 前缘 Swf = {fine['swf']:.5f}，"
                          f"速度 {fine['v_shock_m_s']*day:.4f} m/d，位置 {fine['front_m']:.2f} m。"
                          f"对所有网格的 L1 误差做对数拟合，实测阶数 {s['l1_order']:.3f}。")
    text["balance"] = (f"二维归档运行的逐步最大体积残差为油相 {l['oil_error']:.2e}、水相 {l['water_error']:.2e}，"
                       f"均以当步总注入体积归一化。最大 CFL 为 {l['cfl']:.4f}，Sw 范围为 "
                       f"{l['sw_min']:.5f}–{l['sw_max']:.5f}。守恒残差衡量离散收支，前缘误差还需看网格收敛。")
    text["sample"] = (f"固定种子 {c['seed']}，真值、{c['members']} 个先验实现、历史噪声和同化扰动分别取自独立随机子流。"
                      f"共同地质假设为已知曲流带趋势与指数协方差，背景 {c['background_md']:g} mD，"
                      f"对数场扰动标准差 {c['log_std']:g}，相关长度 {c['correlation_m']:g} m。"
                      "真值不进入先验。场均值指对数渗透率的集合均值，转回物理量为几何平均。")
    ab, cal = m["ablation"],m["calibration"]
    rep = s["replication"]
    text["replication"] = (f"主算例在开发中查看过评分。方案及校准规则冻结后，用下一种子 {rep['seed']} 重新生成"
                           "真值、先验、噪声和同化扰动，只沿用主算例历史确定的区间扩展量。"
                           f"独立算例的场 RMSE 为 {rep['prior']['log_rmse']:.4f} → {rep['posterior']['log_rmse']:.4f}，"
                           f"盲测日产油 RMSE 为 {rep['posterior']['blind_oil_rmse']:.3f} m³/d，"
                           f"原始覆盖 {rep['posterior']['blind_coverage']:.1%}，校准带覆盖 "
                           f"{rep['calibration']['blind_coverage']:.1%}。此项只验证反演和预测，不参与主算例选井控。")
    old = s["v2_baseline"]
    risk = d["ensemble"]
    check = risk["refinement"]
    det, robust = (check["plans"][key]["metrics"] for key in ("deterministic","robust"))
    plan = check["plans"]["robust"]
    text["assim"] = (f"各生产井的区间平均油量、含水率及末步 BHP 与注水井末步 BHP 共同进入观测向量。"
                     f"分井油量、含水率、压力的独立高斯误差标准差为 {c['sigma'][0]*day:g} m³/d、"
                     f"{c['sigma'][1]*100:g} 个百分点、{c['sigma'][2]/mpa:g} MPa。"
                     f"另设独立全场外输计量，标准差 {c['field_sigma']*day:g} m³/d。"
                     f"合计 {m['observation_count']} 个含噪历史读数。全场计量使用独立噪声，累计油量仅作图。"
                     f"压力对井附近流度和流动阻力敏感，见水前也能约束渗透率。"
                     f"白化后按初始历史失配确定几何公比 {c['alpha'][1]/c['alpha'][0]:.4f}，"
                     f"膨胀系数依次为 {_vector(c['alpha'])}，满足 Σ 1/α = 1。"
                     f"Gaspari–Cohn 半径 {c['radius_m']:g} m，支撑截止 {2*c['radius_m']:g} m。"
                     f"全场计量采用归一化的生产井联合空间权重。每轮在网格上恢复损失标准差的 {c['relaxation']:.0%}，保持分析均值。")
    text["ablation"] = (f"固定先验、膨胀序列及共有通道扰动，不同化压力、仅同化采井压力、同化全部井压时，"
                        f"场 RMSE 依次为 {ab['none']['log_rmse']:.4f}、{ab['producers']['log_rmse']:.4f}、"
                        f"{b['log_rmse']:.4f}。保留全部井压、移除独立外输计量时为 {ab['no_meter']['log_rmse']:.4f}。"
                        f"v{old['version']} 已使用生产井 BHP，版本间还改变了观测频率和计量配置。")
    text["score"] = (f"历史白化均方失配下降 {m['mismatch_drop']:.2%}，网格平均标准差收缩 {m['shrinkage']:.2%}。"
                     "盲测期以无噪真值评分，分井三通道使用集合均值，全场使用逐时中位数。")
    text["caution"] = (f"场 RMSE 较先验下降 {1-b['log_rmse']/a['log_rmse']:.2%}。"
                       f"原始 P10–P90 在 {len(m['time_days'])-m['history_rows']} 个盲测月中覆盖 {b['blind_coverage']:.1%}，"
                       f"旧版为 {old['posterior']['blind_coverage']:.1%}。历史校准带覆盖 {cal['blind_coverage']:.1%}，"
                       f"平均宽度由 {b['blind_width']:.2f} 增至 {cal['blind_width']:.2f} m³/d。"
                       "原始集合仍偏窄。单个合成真值上的月度命中率不能证明总体校准。")
    text["calibration"] = (f"以 {len(cal['origin_scores'])} 个历史截点滚动回测。每次从原先验开始，仅由截点前及当日数据"
                           f"重新估计膨胀系数并同化。按月对照后续历史外输计量，每个截点取其预测轨迹中最大的 "
                           f"max(P10 − 观测, 观测 − P90)。对这些分数升序取第 {cal['rank']} 项，"
                           f"截零后得到两侧各 {cal['margin_m3_d']:.3f} m³/d 的扩展量，按总液量裁剪。"
                           "轨迹最差月校准带与原始逐月分位带含义不同。窗口重叠、仪表有噪声、预测长度不同，"
                           "没有独立同分布的覆盖保证。扩展量在盲测前冻结，不改变后验成员、P50 或优化目标。")
    con = d["constraints"]
    targets = _vector(v["target_dd_mpa"]) if v["target_dd_mpa"] else "均衡定液"
    text["control"] = (f"确定性对照在后验几何均值模型重放历史，从同一个决策日状态比较两方案。固定注采比 "
                       f"{con['voidage_ratio']:g}，单井配注 {con['min_injection']*day:g}–{con['max_injection']*day:g} m³/d，"
                       f"全井 BHP 限值 {con['min_bhp']/mpa:g}–{con['max_bhp']/mpa:g} MPa，生产压差限值 "
                       f"{con['min_drawdown']/mpa:g}–{con['max_drawdown']/mpa:g} MPa。"
                       f"坐标搜索尝试 {d['attempted']} 个方案，{d['feasible']} 个可行。"
                       f"西南、东南、中央、西北、东北生产井压差目标依次为 {targets} MPa，每步按总采液量共同缩放。")
    e = d["economics"]
    text["econ"] = (f"油价 {e['oil_price']:g} USD/m³，注水与采出水处理单价分别为 {e['injection_cost']:g} 和 "
                    f"{e['produced_water_cost']:g} USD/m³。年 OPEX {e['opex_year']:,.0f} USD，期初 CAPEX "
                    f"{e['capex']:,.0f} USD，年有效折现率 {e['discount']:.1%}。按区间末折现，"
                    f"归档的敏感性分析在固定均值场方案下逐项扰动 ±{d['sensitivity_change']:.0%}。价格为合成情景假设。")
    text["gain"] = (f"仅在均值场上，确定性优化较均衡增油 {v['oil_m3']-u['oil_m3']:,.1f} m³，采出程度增加 {100*d['gain_rf']:.4f} 个百分点，"
                    f"NPV 增加 {d['gain_usd']:,.0f} USD（{d['gain_usd']/u['npv_usd']:.2%}）。"
                    f"步长上限由 {d['max_dt_s']/day:g} 天减至 {d['refinement']['max_dt_s']/day:g} 天，"
                    f"固定方案复算增量为 {d['refinement']['gain_usd']:,.0f} USD。")
    text["risk"] = (f"每个方案在全部 {risk['members']} 个后验地质实现上与同成员的均衡方案成对比较。"
                    f"半步长下，均值场优化与鲁棒优化的期望增量分别为 {det['mean_usd']:,.0f} 和 "
                    f"{robust['mean_usd']:,.0f} USD，P10 为 {det['p10_usd']:,.0f} 和 {robust['p10_usd']:,.0f} USD，"
                    f"正收益比例为 {det['positive_share']:.1%} 和 {robust['positive_share']:.1%}。"
                    f"鲁棒方案最差成员为 {min(plan['gains_usd']):,.0f} USD，仍存在亏损。"
                    "优化和复核使用同一组后验，胜率仅描述样本内结果。")
    text["policy"] = (f"每个地质实现独立重放历史。均衡方案等配注、等采液。确定性优化沿用均值场上的配注和相对压差搜索。"
                      "鲁棒搜索纳入前两套方案，再用固定分井采液配额和配注量做对称扰动。"
                      "在总量不变的正交方向上估计每个成员的局部二次响应，投影次梯度生成联合候选，"
                      f"共用正演评估 {len(risk['candidates'])} 个候选。任何成员在任一步越限即淘汰。"
                      "两种优化的井控参数化也有差异，不能把收益差全部归因于风险权重。"
                      f"鲁棒配注（西、东、南、北）为 {_vector(plan['injection_m3_d'])} m³/d，"
                      f"采液（西南、东南、中央、西北、东北）为 {_vector(plan['production_m3_d'])} m³/d。"
                      f"半步长全员 BHP 范围 {plan['limits']['min_bhp_pa']/mpa:.3f}–{plan['limits']['max_bhp_pa']/mpa:.3f} MPa。")
    text["objective"] = (f"令 Gᵢ 为同一成员的 NPV 差，最大化 E[G] − λ(E[G] − CVaR)，λ = {risk['risk_weight']:g}。"
                         f"CVaR 为收益最低 {risk['tail']:.0%} 成员的平均增量，P10 是低分位点，两者越高越好。"
                         "正收益严格按 Gᵢ > 0 计。全员使用同一方案，半步长复核只细化决策日后的积分。")
    text["scope"] = ("合成孪生实验。正演与反演共用网格和物理假设，未检验结构误差。"
                     "二维为单层、等温、无重力、无毛管驱动，油水采用共同的线性化有效储集项，体积系数取单位值。"
                     "局部搜索不保证全局最优。未计税费、残值或井筒多相流。结果不可直接外推为现场收益。")
    inv.extend([("历史校准带平均宽度（m³/d）","—",f"{cal['blind_width']:.3f}"),
                ("历史校准带盲测覆盖率","—",f"{cal['blind_coverage']:.1%}")])
    return text,checks,inv,schemes


def _extensions(s):
    e, late, z = s["polymer_eor"], s["late_eor"], s["multilayer_3d"]
    g, p = s["grid"], e["model"]
    a,b = e["water"],e["polymer"]
    u,v = z["commingled"],z["selective"]
    q = b["inventory_kg"][-1]
    def percent(values):
        return " / ".join(f"{x:.2%}" for x in values)
    def errors(cases, keys):
        return " / ".join(f"{max(max(r['diagnostics'][k]) for r in cases):.2e}" for k in keys)
    polymer = [
        ("后验代表模型","继续水驱","聚合物段塞"),
        ("参考端点流度比",f"{e['mobility_water']:.3f}",f"{e['mobility_polymer']:.3f}"),
        ("预测累计产油（m³）",f"{a['oil_m3']:,.1f}",f"{b['oil_m3']:,.1f}"),
        ("末期波及比例",f"{a['sweep']:.2%}",f"{b['sweep']:.2%}"),
        ("末期含水率",f"{a['water_cut'][-1]:.2%}",f"{b['water_cut'][-1]:.2%}"),
        ("峰值注井压力（MPa）",*[f"{r['max_injector_pa']/s['conversion']['mpa_pa']:.2f}" for r in (a,b)])]
    layers = [("层序均为顶 / 中 / 底","笼统注水","分层配注")]
    for label,key in (("累计注水占比","shares"),("按产出层计的采出程度","recovery"),
                      ("层内原始油量净降幅","depletion"),("末期平均 Sw","mean_sw"),
                      ("末期波及比例","sweep")):
        layers.append((label,percent(u[key]),percent(v[key])))
    for label,key in (("层间波及标准差","sweep_sd"),("全场采出程度","total_rf")):
        layers.append((label,f"{u[key]:.3%}",f"{v[key]:.3%}"))
    text = {}
    text["slug"] = (f"以 ES-MDA 后验几何均值重放历史。第 {e['start_day']:g} 天起保持总注采各 "
        f"{e['rate_m3_d']:g} m³/d，注入 {e['ppm']:g} ppm、{e['slug_pv']:g} 个初始孔隙体积（PV），"
        f"第 {e['stop_day']:.2f} 天切回水驱，比较至第 {e['time_days'][-1]:g} 天。预测期长于盲测期。"
        f"波及用末期 Sw ≥ {e['sweep_sw']:.2f} 的等体积网格占比近似，受阈值和网格影响。")
    text["mix"] = (f"以水密度 {z['densities'][1]:g} kg/m³ 换算 ppm，C 的单位为 kg/m³。"
        f"Flory–Huggins 型经验增粘多项式取系数 {_vector(p['flory'])}。相对黏度 R = 1 + "
        f"(aC + bC² + cC³)[1 + (τγ)²]^((n−1)/2)，Carreau 参数 τ = {p['relaxation_s']:g} s、n = {p['index']:g}。"
        f"γ 用上一步过格水通量除以代表截面积及 √(kφ)，再乘 {p['shear_factor']:g} 估算。"
        f"Todd–Longstaff 混合参数 ω = {p['omega']:g}，溶剂与聚合物黏度倍数分别取 U = R(C)^ω、"
        "P = U R(max(C,C入))^(1−ω)。以 x = min(C/C入,1) 得流度倍数 J = (1−x)/U + x/P，"
        "随水相通量携带的有效浓度为 C/(PJ)。阻力按历史峰值浓度的 Langmuir 占位率由 1 "
        f"增至上限 RRF = {p['rrf']:g}。表中 M 取注入相与油相端点流度之比，"
        f"按原液、参考剪切率 {e['shear_ref_s']:g} s⁻¹ 和对应阻力计算。")
    text["mass"] = (f"单格聚合物库存为 V Sw (1−IPV) C + M岩 A C/(H+C)。IPV = {p['ipv']:.1%}，"
        f"干岩密度 {p['rock_kg_m3']:g} kg/m³，A = {p['capacity_kg_kg']*1e6:g} μg/g，H = {p['half_kg_m3']:g} kg/m³。"
        f"按上游有效浓度显式输运后解正根，得到可逆平衡吸附量。主方案注入 {q[0]:,.1f} kg，"
        f"产出 {q[1]:,.1f} kg，末期自由相 {q[2]:,.1f} kg、吸附相 {q[3]:,.1f} kg。"
        f"油 / 水 / 聚合物最大相对残差 {errors([b],['oil_error','water_error','polymer_error'])}。"
        "油水按当步总注量归一，聚合物按累计注入质量归一。")
    text["funnel"] = (f"主方案第 {e['gap_day']:g} 天相对水驱的含水率降幅最大，为 {100*e['max_cut_gap']:.2f} 个百分点。"
        f"自身最大回落 {100*e['cut_drop']:.2f} 个百分点。另在同一模型持续水驱至第 {late['start_day']:g} 天再转注，"
        f"含水率从第 {late['peak_day']:g} 天至第 {late['trough_day']:g} 天下降 {100*late['cut_drop']:.2f} 个百分点，"
        "随后回升，出现绝对含水漏斗。晚转注为独立机理对照，不计入主方案收益。")
    text["value"] = (f"主方案模拟增油 {e['gain_m3']:,.1f} m³，油密度 {e['oil_t_m3']:g} t/m³，"
        f"投聚 {e['polymer_t']:.3f} t，吨聚增油 {e['gain_t_t']:.2f} t/t。油价 {e['oil_usd_bbl']:g} USD/bbl"
        f"（{e['bbl_m3']:g} bbl/m³），节水处理费 {e['water_usd_m3']:g} USD/m³，"
        f"药价 {e['polymer_usd_kg']:g} USD/kg，配注设施期初 CAPEX {e['capex_usd']:,.0f} USD。"
        f"增油收入与少产水节费之和扣当期药费，以 {e['discount']:.1%} 年利率折至转注日，再扣设施投资，"
        f"增量 NPV 为 {e['gain_usd']:,.0f} USD。两方案等采液等注入，共同成本相消。")
    text["three"] = (f"独立三维合成实验从初始状态起算，{g['nx']} × {g['ny']} × {len(z['scales'])} 格，"
        f"各层厚 {g['h']:g} m。顶至底水平渗透率按后验场的 {_vector(z['scales'])} 倍构造，"
        f"kv/kh = {z['kv_kh']:g}。总注采各 {z['total_m3_d']:g} m³/d，运行 {z['days']:g} 天。"
        "笼统注水按各井共同基准井底压力和井格总流度动态分配，分层方案指定各井层份额。两者生产井均合采，"
        "通过消去井底压力耦合各层，假设理想止回阀。")
    text["gravity"] = (f"深度向下，以初始油相静水压力为基准，油水密度依次为 {_vector(z['densities'])} kg/m³。"
        f"向下水势差比油势差多 ΔρgΔz，g = {z['gravity']:g} m/s²。垂向传导率取 kv 调和平均乘面积除以层距，"
        f"各相按自身势差迎风，可反向流动。分层配注下，相对关重力，层均 Sw 变化为 "
        f"{_vector([100*x for x in z['gravity_delta_sw']])} 个百分点。底层水增多、顶层剩余油增多。"
        f"上、下界面累计净向下水量为 {_vector(v['water_down_m3'])} m³，其中亦含压差驱动。")
    text["allocation"] = (f"分层配注使全场采出程度改变 {100*z['gain_rf']:+.3f} 个百分点。"
        f"波及比例按 Sw ≥ {z['sweep_sw']:.2f} 计，三层采用总体标准差。产层累计油量除以该层初始油量计为分层采出程度，"
        "跨层来油也计入产出层。层内库存降幅另列，波及更均衡不保证产油份额更均衡。"
        f"三组运行逐步油 / 水最大相对残差 {errors([u,v,z['no_gravity']],['oil_error','water_error'])}。")
    day = s["conversion"]["day_s"]
    text["value"] += (f"固定历史末态，将两方案预测步长上限从 {e['max_dt_s']/day:g} 天减至 "
        f"{e['refinement']['max_dt_s']/day:g} 天后，增油 {e['refinement']['gain_m3']:,.1f} m³，"
        f"增量 NPV 为 {e['refinement']['gain_usd']:,.0f} USD。")
    text["allocation"] += (f"步长上限由 {z['max_dt_s']/day:g} 天减至 {z['refinement']['max_dt_s']/day:g} 天，"
        f"全场采出程度差为 {100*z['refinement']['gain_rf']:+.3f} 个百分点。")
    text["bounds"] = ("扩展实验采用定率井控，未沿用注采优化的井压筛选。未标定聚合物流变、降解、盐度、"
        "机械捕集、配注能耗或增量运维费。三维层间结构与密度为设定值，井筒采用统一油相压力基准，"
        "忽略井内摩阻与密度变化。两项扩展均未做集合反演、现场校验或独立网格收敛论证。")
    return text,polymer,layers


def _markdown(s,paths,t,checks,inv,schemes,polymer,layers):
    c,m,d,f = s["config"],s["matching"],s["design"],s["fluid"]
    a,b = m["prior"],m["posterior"]
    links = [f"![{label}](docs/figures/{p.name})" for label,p in
             zip(("一维解析基准","对数渗透率","历史与盲测","注采方案","聚合物段塞驱","三维层间窜流"),paths,strict=True)]
    e,z = s["polymer_eor"],s["multilayer_3d"]
    u,v = z["commingled"],z["selective"]
    risk = d["ensemble"]
    det,robust = (risk["refinement"]["plans"][k]["metrics"] for k in ("deterministic","robust"))
    bullets = f"""- 用 Python / NumPy 实现有限体积 IMPES 和 Peaceman 井模型，以 Welge 激波做独立解析校验，多网格 L1 实测收敛阶 {s['l1_order']:.2f}，二维油水最大逐步体积残差分别为 {s['limits_2d']['oil_error']:.2e}、{s['limits_2d']['water_error']:.2e}。
- 在合成河道油藏上用九井 BHP、分井产油、含水率与独立外输计量做局部化 ES-MDA，场 RMSE 由 {a['log_rmse']:.4f} 降至 {b['log_rmse']:.4f}，R 从 {a['corr']:.4f} 提升至 {b['corr']:.4f}。盲测原始分位带覆盖 {b['blind_coverage']:.1%}，历史滚动校准带覆盖 {m['calibration']['blind_coverage']:.1%}。
- 基于 {risk['members']} 个后验实现进行约束 Mean–CVaR 注采优化，半步长复核中，均值场优化到鲁棒方案的样本内期望增量 NPV 从 {det['mean_usd']:,.0f} 提至 {robust['mean_usd']:,.0f} USD，P10 从 {det['p10_usd']:,.0f} 提至 {robust['p10_usd']:,.0f} USD。"""
    bullets += f"""
- 编写含可逆吸附、不可及孔隙、残余阻力和剪切变稀的聚合物输运模型，在后验合成算例中以 {e['slug_pv']:g} PV 段塞获得 {e['gain_t_t']:.2f} t/t 的模拟吨聚增油，计入药费与设施投资后增量 NPV 为 {e['gain_usd']:,.0f} USD。
- 实现分相势迎风的三维多层模拟，验证重力分异和层间收支。分层配注将层间波及比例标准差从 {u['sweep_sd']:.2%} 降至 {v['sweep_sd']:.2%}，全场模拟采出程度提高 {100*z['gain_rf']:.3f} 个百分点，并提供本地交互试算。"""
    answers = f"""### 为什么总压隐式，饱和度仍需 CFL 控制？

隐式压力缓解压力扩散的时间步限制。水通量用旧饱和度计算，显式输运仍受特征速度约束。以分流量导数上界乘单元总流出量和步长，再除以旧有效孔隙体积。超限则缩短时间步并重求压力。弱可压缩时另查新库存与饱和度边界，越界拒步。

### 调和平均和迎风分别解决什么问题？

调和平均把两侧半格渗流阻力串联，避免高估低渗隔层的通量。迎风法按照新压力势差选择上游相流度，方向反转时迭代更新。它能稳定捕捉激波，也会产生数值扩散，所以需要报告多网格误差。

### 如何验证激波速度与两相守恒？

Welge 切线要求 f′(Sf) = [f(Sf) − f(Swc)] / (Sf − Swc)。将斜率乘达西速度并除以孔隙度，得到激波速度。每一步分别计算油水库存变化减去净井源，内部面成对抵消。{t['balance']}

### 为什么 ES-MDA 重复使用历史数据不会按次数放大信息？

在线性高斯极限下，各轮观测协方差乘 α，新增精度按 1/α 累加到一次观测的精度。非线性情况下每轮重跑正演并扰动观测。局部化削弱远距虚假相关，SVD 控制逆问题数值病态。{t['caution']}

### 为什么均值场优化会陷入 Flaw of Averages？

渗透率通过面传导率、井指数、含水前缘和压差分配非线性地影响现金流。通常 NPV(u, exp(E[ln k])) ≠ E[NPV(u, k)]。平均场平滑了局部高速水窜路径，同一压差组合在各实现上的产液分配也不同。{t['gain']} {t['risk']}

### 如何保护下行收益，又怎样避免把优化内的胜率当作泛化性能？

{t['objective']} {t['policy']} 要评价样本外收益，需要新增独立地质实现、冻结方案并再次复算。P10 转正仍可能有亏损，尾部样本少时应报告全部成员。

### 为什么要同时报告两条盲测区间？

{t['calibration']}

### 为什么 NPV 排名可能和采出程度不同？

NPV 受产油时点、水处理费用和折现影响，采出程度只看累计产油占初始地质储量的比例。比较时固定初始状态和总量预算，同时核查井压与步长敏感性。{t['gain']}"""
    answers += f"""

### 聚合物如何控制流度，为什么要追踪两项聚合物库存？

增粘和滞留引起的水相阻力降低了水相流度，水相沿高渗通道突进的优势减弱。剪切变稀会削弱增粘。吸附使前缘滞后，IPV 减少自由相储集空间，可能加快前缘传播。{t['mass']}

### 如何识别含水漏斗？

先看同一条曲线是否先降后升，再对照继续水驱。流度控制改变分流量，油带抵达生产井时含水可能下降，后续水驱稀释段塞后又回升。{t['funnel']}

### 如何把重力超覆与高渗层突进区分开？

保持配注和地质场不变，仅关闭重力。另用等渗等注采三层排除层间非均质。关闭垂向渗流并隔离井筒后，还应能逐层复现二维结果。{t['gravity']}

### 分层配注为什么可能提高采出程度？

把部分注入量从早期见水的高渗层转给欠波及层，降低无效水循环。比较时保持总量、时间和生产井控制规则一致。{t['allocation']}

{t['bounds']}"""
    readme = f"""# ResFlow-ESMDA v{s['version']}

**九井联合反演、鲁棒注采优化与提高采收率** · [静态自包含报告](docs/resflow_report.html) · [数值归档](results/summary.json)

A reproducible synthetic waterflood study in Python. A finite-volume IMPES solver feeds localized ES-MDA, a held-out forecast and constrained NPV optimization. All figures and reported measurements are rebuilt from one JSON archive.

## 版本对照

{_table(_versions(s))}

旧版指标取自原归档快照，版本间的监测与后验集合不同。同一集合上三套方案的比较见开发方案一节。

## 离线复现 / Reproduce

使用已安装 NumPy、Matplotlib 的 Python 3.12 环境，在仓库根目录运行。无需网络。实测环境为 Python {s['software']['python']}、NumPy {s['software']['numpy']}、Matplotlib {s['software']['matplotlib']}。

```sh
python -m unittest discover -s tests -v
python run_demo.py
```

开发安装可用 `python -m pip install -e .`。离线环境已备齐 setuptools 构建工具和运行依赖时，可加 `--no-index --no-build-isolation --no-deps`。CI 覆盖 Python 3.11 与 3.12。工作台请从带有归档的项目目录启动。

第二条命令重算并覆盖结果、{s['dpi']} dpi PNG、HTML 和本页 README。修改文字请编辑 `resflow/reporting.py`。图表由 `resflow/visualization.py` 使用 Agg 离线绘制。依赖范围见 `requirements.txt`。

## 本地工作台 / Workbench

运行 `python -m resflow.web_app --port 8765`，在本机打开 [工作台](http://127.0.0.1:8765/)。按 Ctrl+C 停止。只绑定回环地址，使用内置 HTML、SVG 与浏览器脚本。服务启动时读取归档快照，重建归档后需重启服务。若未保留归档，先运行演示生成它，再执行包含 HTTP 的测试。

- `GET /api/health` 返回状态与版本，`GET /api/summary` 返回完整归档，`GET /api/ensemble` 返回候选、井控、成员现金流和复核结果。可在工作台切换两档步长并悬停查看每个成员收益。
- `POST /api/simulate_eor` 接收 JSON `{{"ppm":{e['ppm']:g},"slug_pv":{e['slug_pv']:g},"oil_usd_bbl":{e['oil_usd_bbl']:g},"polymer_usd_kg":{e['polymer_usd_kg']:g},"discount":{e['discount']:g}}}`。折现率为小数。零浓度或零段塞不建站，吨聚增油为空。
- `POST /api/simulate_3d` 接收 JSON `{{"kv_kh":{z['kv_kh']:g},"fractions":[{','.join(f'{x:g}' for x in v['shares'])}]}}`。三层份额自顶向底且和为一，网页自动归一化权重。返回笼统、分层与无重力对照，场数组依次为层、行、列。

POST 使用 `application/json`。两接口调用真实求解器，不覆盖基准文件。前端仅在本地重绘，无第三方脚本。

## 架构 / Workflow

```text
fluid_rock.py   Corey + Welge ───────────────► 1D validation
                      │
simulator.py    FVM / IMPES ◄──────────────► synthetic wells
                      │                            │ historical data only
history_matching.py   prior ──► ES-MDA ◄───────────┘
                                  ├──► frozen ensemble ──► blind scoring
optimization.py                  └──► mean field + ensemble ──► paired Mean–CVaR
polymer_eor.py + multilayer_3d.py ◄── representative field ──► web_app.py
run_demo.py     results/summary.json ──► visualization.py + reporting.py
```

{t['case']}

**结果解读。** {t['caution']} {t['gain']}

**后验风险。** {t['risk']}

## 物理与校验 / Physics

内部用 m、Pa、s、m³/s、m²。1 mD = {s['conversion']['md_m2']:.8g} m²，1 MPa = {s['conversion']['mpa_pa']:g} Pa，1 d = {s['conversion']['day_s']:g} s。对数渗透率用无量纲 ln(k / 1 mD)。

- Corey 有效饱和度 X = (Sw − Swc)/(1 − Swc − Sor)，Swc = {f['swc']:g}，Sor = {f['sor']:g}。krw = {f['krw_end']:g} X²，kro = {f['kro_end']:g} (1−X)²。水、油黏度依次为 {f['mu_w']:g}、{f['mu_o']:g} Pa·s。相流度 λ = kr/μ，fw = λw/λt。另提供 Pc = {f['pc_scale']:g} (1−X)² Pa 的物性曲线，动力学中关闭毛管项。
- 一维驱替用纯水定通量、出口定压、初始 Swc。不可压时各面总通量相等，从出口反向累加压降是三对角压力方程的直接解。二维算例采用封闭外边界、各向同性渗透率，集合压力按网格行做分块三对角消元，小批量保留稠密直接法。
- 对单元 i，面通量 Fij = (A/d) kh λt,up (pi − pj)，kh 是调和平均。压力式 PV₀ ct Δp/Δt + ΣFij = qi，其中井源注入为正。ct = {s['grid']['ct']:.2e} Pa⁻¹ 为岩石及流体等效总压缩系数。储集量 V = PV₀[1 + ct(p−p₀)]。水相显式更新 Δ(V Sw) = Δt(qw − Σfw,up Fij)，油相库存为 V(1−Sw)。这是共用压缩系数的参考体积近似。
- Peaceman 等效半径 re = 0.14√(Δx²+Δy²)，零表皮 WI = 2πkh/ln(re/rw)，这里 k 为井格渗透率，h 为厚度。井压差绝对值为 q/(WI λt)。注入流体为纯水，注入井压采用井格总流度近似。生产井按分流量劈分。

{t['validation']}

{_table(checks)}

{t['balance']}

{links[0]}

## 反演与预测 / Inversion and forecast

{t['sample']}

{t['assim']}

{t['ablation']}

采用 Emerick & Reynolds (2013) 的随机 ES-MDA。白化后按下式更新，其中 A、B 分别是模型和预测数据的集合异常，Cxy = AᵀB/(Ne−1)，Cyy = BᵀB/(Ne−1)。ρ 表示基于井与网格坐标的局部化权重，∘ 表示逐元乘。各轮满足 Σ 1/α = 1。

```text
K = (ρxy ∘ Cxy) [(ρyy ∘ Cyy) + α I]⁺
mᵢ ← mᵢ + K (d + √α εᵢ − g(mᵢ)),   εᵢ = zᵢ − mean(z),   zᵢ ~ N(0, I)
```

初始历史标准化均方失配为 J₀，轮数 M。几何公比 r = clip(max(1,J₀)^(−1/(2M)), 0.5, 0.9)，αⱼ = rʲ Σ r⁻ⁱ。白化系统由正半定协方差加正对角构成，谱界能排除截断时直接求解，否则按相对阈值 {c['rcond']:.0e} 截断 SVD。

只向 `assimilate` 传入历史观测。后验冻结以后才对真值、先验和后验分别从自己的历史末态续算。盲测保持历史井控，优化是另一条独立的情景分支。

{_table(inv)}

{t['score']}

{t['calibration']}

**独立复验。** {t['replication']}

{links[1]}

{links[2]}

## 开发方案 / Waterflood economics

### 全后验集合上的成对增量（USD）

{t['objective']}

{t['policy']}

{_table(_ensemble_table(s))}

{t['risk']}

{links[3]}

### 确定性对照在单个均值场上的表现

{t['control']}

均衡方案等配注、生产井等采液。优化方案在注井间成对转移配额，逐井改变目标压差。生产量按 WI λt Δp 的比例分摊，限值在每个模拟步检查。搜索只接受 NPV 改善。原始地质储量为 {d['ooip_m3']:,.0f} m³，采出程度 = 历史与未来累计产油 / 原始地质储量。

{_table(schemes)}

{t['econ']}

```text
NPV = −CAPEX + Σ [Po ΔVo − Ci ΔVi − Cw ΔVw − OPEX Δt_year] / (1+r)^t_year
```

{t['gain']}

## 聚合物驱与增量经济 / Polymer EOR

{t['slug']}

{_table(polymer)}

{t['mix']}

{t['mass']}

{t['funnel']}

{t['value']}

{links[4]}

## 三维重力分异与分层配注 / Layer allocation

{t['three']}

{_table(layers)}

{t['gravity']}

{t['allocation']}

{links[5]}

## 工程边界与归档 / Scope

{t['scope']}

{t['bounds']}

`polymer_eor` 与 `late_eor` 分别保存主方案和晚转注对照。`inventory_kg` 按累计注入、累计产出、自由相、吸附相排列。时间以开发起点为零，曲线为区间均值，段塞终止日额外分段。`multilayer_3d` 中 `water_down_m3` 和 `oil_down_m3` 为各界面累计净向下体积。三维仅关闭重力仍有压差窜流，kv 为零时合采井仍可重新分配产量。

归档中 `matching.prior.quantiles` 和 `matching.posterior.quantiles` 的轴顺序为分位、时间、全场指标。同级 `log_members` 可复核集合与真值是否重复。分井数组按时间、生产井、通道排列。网格按西向东、南向北展平。逐步日志记录步长、CFL、饱和度极值、油水残差，集合日志逐步取最不利值。历史各轮与预测运行见 `matching.logs`，开发方案见 `design`，各后验成员的复核见 `design.ensemble.refinement.plans`。`design.ensemble.candidates` 保留全体候选的成对增量和约束极值。`matching.calibration.rows` 保留历史截点及分数。`v2_baseline` 来自升级前从原 summary.json 提取的 `results/v2_baseline.json`，只用于对照。

项目代码采用 [MIT 许可](LICENSE)。

## 技术说明与常见问题

{answers}

## 方法出处

- Buckley & Leverett (1942), *Mechanism of Fluid Displacement in Sands*.
- Welge (1952), *A Simplified Method for Computing Oil Recovery by Gas or Water Drive*.
- Peaceman (1978), *Interpretation of Well-Block Pressures in Numerical Reservoir Simulation*.
- Gaspari & Cohn (1999), *Construction of Correlation Functions in Two and Three Dimensions*.
- Emerick & Reynolds (2013), *Ensemble Smoother with Multiple Data Assimilation*.
"""
    return readme

def publish(s, paths, root):
    t, checks, inv, schemes = _data(s)
    extra,polymer,layers = _extensions(s)
    t.update(extra)
    md = _markdown(s,paths,t,checks,inv,schemes,polymer,layers)
    (root/"README.md").write_text(md,encoding="utf-8")
    m,d = s["matching"], s["design"]
    def picture(i,alt):
        encoded = b64encode(paths[i].read_bytes()).decode("ascii")
        return f'<figure><img alt="{alt}" src="data:image/png;base64,{encoded}"></figure>'
    html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ResFlow-ESMDA v{s['version']} · 油藏工程计算报告</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eef3f6;color:#16334c;font:16px/1.85 system-ui,"Microsoft YaHei",sans-serif}}
main{{width:min(1060px,100%);margin:auto;padding:24px}}header,section{{padding:clamp(18px,4vw,48px);margin:0 0 22px;border-radius:14px;background:white}}
header{{background:#102e45;color:#f3fafc}}small{{color:#89d8cd;font-weight:700;letter-spacing:.13em}}
h1,h2,h3{{line-height:1.4;margin:.6em 0}}h1{{font-size:clamp(26px,4vw,42px)}}h2{{border-left:5px solid #00857a;padding-left:14px}}h3{{color:#006d69}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:16px;margin-top:28px}}
.cards div{{border-top:1px solid #7da2b7;padding-top:14px}}b{{display:block;font-size:1.65em;color:#95e4d0}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.94em}}
th,td{{padding:10px;border-bottom:1px solid #dae6ec;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}th{{background:#eaf3f5}}tr:nth-child(odd){{background:#f7fafb}}
figure{{margin:28px 0 0}}img{{width:100%;height:auto;display:block}}aside{{background:#fff3df;padding:18px 22px;border-left:4px solid #d37c32}}
@media(max-width:620px){{main{{padding:6px}}section,header{{border-radius:0}}body{{font-size:14px}}}}
@media print{{body,header{{background:white;color:black}}b,small{{color:#125b62}}main,section,header{{padding:0}}figure,table{{break-inside:avoid}}}}
</style>
<main><header><small>RESFLOW-ESMDA v{s['version']} &nbsp; / &nbsp; RESERVOIR ENGINEERING</small>
<h1>九井联合反演、鲁棒注采优化与提高采收率</h1>
<p>合成孪生实验 · 静态自包含报告 · 图表和指标来自 results/summary.json</p>
<div class="cards"><div>历史标准化失配降幅<b>{m['mismatch_drop']:.2%}</b></div>
<div>后验盲测日产油 RMSE<b>{m['posterior']['blind_oil_rmse']:.2f} m³/d</b></div>
<div>鲁棒期望增量 NPV<b>{d['ensemble']['refinement']['plans']['robust']['metrics']['mean_usd']:,.0f} USD</b></div></div></header>
<section><h2>版本对照</h2>{_table(_versions(s),True)}<p>历史监测与后验集合不同。同集合比较见鲁棒优化一节。</p></section>
<section><h2>算例与守恒验证</h2><p>{t['case']}</p>
<p>二维有限体积 IMPES 使用调和平均、上游流度和 Peaceman 井指数。隐式求压力，显式更新水相体积，按 CFL 和物理边界拒绝不稳定的时间步。内部单位为 m、Pa、s、m³/s 和 m²。</p>
<p>{t['validation']}</p>{_table(checks,True)}<p>{t['balance']}</p>{picture(0,"激波前缘、网格误差和分相残差")}</section>
<section><h2>由历史观测约束渗透率场</h2><p>{t['sample']}</p><p>{t['assim']}</p><p>{t['ablation']}</p>
{picture(1,"真值、先验、后验与后验标准差")}</section>
<section><h2>冻结后验后的盲测</h2><p>真值、先验与后验分别从各自的历史末态继续计算，保持原井控。未来数据只用于评分。</p>
{_table(inv,True)}<p>{t['score']}</p><p>{t['calibration']}</p><aside>{t['caution']}</aside>
<h3>独立复验</h3><p>{t['replication']}</p>{picture(2,"历史与未来产油、含水率和累计产油")}</section>
<section><h2>鲁棒集合优化与下行风险</h2><p>{t['objective']}</p><p>{t['policy']}</p>
<h3>三方案成对增量（USD）</h3>{_table(_ensemble_table(s),True)}<p>{t['risk']}</p>
{picture(3,"全体成员的增量 NPV 分布与同成员配对比较")}
<h3>均值场上的确定性对照</h3><p>{t['control']}</p>{_table(schemes,True)}
<p>{t['econ']}</p><p>{t['gain']}</p>
</section><section><h2>聚合物段塞与经济门槛</h2><p>{t['slug']}</p>{_table(polymer,True)}
<p>{t['funnel']}</p>{picture(4,"两种转注时机、浓度场、剩余油及药价敏感性")}<p>{t['value']}</p>
<h3>流度与组分守恒</h3><p>{t['mix']}</p><p>{t['mass']}</p></section>
<section><h2>三维层间窜流与配注</h2><p>{t['three']}</p>{_table(layers,True)}
<p>{t['gravity']}</p>{picture(5,"三层含水饱和度与重力对照、分层采出和波及")}<p>{t['allocation']}</p>
<h3>适用边界</h3><aside>{t['scope']} {t['bounds']}</aside></section></main></html>"""
    (root/"docs"/"resflow_report.html").write_text(html,encoding="utf-8")
