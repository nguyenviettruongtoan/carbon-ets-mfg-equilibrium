"""Render 6 publication-quality PNG figures and Plotly CDN dashboard (< 300 KB)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = {
    "navy": "#0F172A", "blue": "#2563EB", "teal": "#0D9488",
    "amber": "#D97706", "red": "#DC2626", "purple": "#7C3AED", "gray": "#64748B",
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#F8FAFC", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7, "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": True,
    "legend.facecolor": "white", "legend.edgecolor": "#CBD5E1", "legend.fontsize": 8,
    "savefig.dpi": 220, "savefig.bbox": "tight",
})


def make_fig1(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "mfg_convergence.csv")
    tr = pd.read_csv(r / "msr_trajectories.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    cols = {
        "Undamped Fixed-Point (ω=1.0)": PAL["red"],
        "Aggressive Fixed-Point (ω=0.75)": PAL["amber"],
        "Damped Picard (ω=0.25)": PAL["blue"],
        "Fictitious Play (1/(k+3))": PAL["teal"],
    }
    for m, col in cols.items():
        s = df[df["method"] == m]
        axes[0].semilogy(s["iter"], np.maximum(s["residual"], 1e-6), color=col, lw=2.0, label=m)
    axes[0].set_xlabel("MFG Sweep Iteration")
    axes[0].set_ylabel("Price Residual (log scale)")
    axes[0].set_title("A. Cobweb Oscillation vs Fictitious Play Convergence")
    axes[0].legend(loc="best", fontsize=7.6)

    for sc, col, ls in [("No MSR", PAL["gray"], "--"), ("MSR 12% + Cancel", PAL["blue"], "-."), ("EU ETS MSR 24% + Cancel", PAL["teal"], "-"), ("Aggressive MSR 36% + Cancel", PAL["red"], "-")]:
        s = tr[tr["scenario"] == sc]
        axes[1].plot(s["period"], s["eq_price"], color=col, ls=ls, lw=2.0, label=sc)
    axes[1].set_xlabel("Compliance Year t")
    axes[1].set_ylabel("Equilibrium Carbon Price (EUR/tCO2)")
    axes[1].set_title("B. Hotelling Price Trajectory Under MSR Rules")
    axes[1].legend(loc="upper left", fontsize=7.6)
    fig.suptitle("Mean-Field Game Equilibrium Convergence & EU ETS Price Paths", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig1_mfg_convergence.png")
    plt.close(fig)


def make_fig2(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "msr_green_paradox.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    x = np.arange(len(df))
    axes[0].bar(x - 0.18, df["eq_price_t0"], width=0.35, color=PAL["blue"], label="Year-0 Spot Price")
    axes[0].bar(x + 0.18, df["price_p95_mean"], width=0.35, color=PAL["red"], label="Stochastic P95 Spike")
    short_lbls = [
        s.replace("EU ETS MSR 24% + Cancel", "EU MSR 24%\n+ Cancel")
         .replace("Aggressive MSR 36% + Cancel", "Aggr. MSR 36%\n+ Cancel")
         .replace(" + ", "\n+ ")
         .replace(" (", "\n(")
        for s in df["scenario"]
    ]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_lbls, fontsize=8.5)
    axes[0].set_ylabel("Carbon Price (EUR/tCO2)")
    axes[0].set_title("A. MSR Cancellation Green-Paradox Price Spike")
    axes[0].legend(loc="upper left")

    axes[1].bar(x - 0.18, df["total_cancelled_mt"], width=0.35, color=PAL["purple"], label="Allowances Cancelled (Mt)")
    ax2 = axes[1].twinx()
    ax2.plot(x + 0.18, df["price_vol_mean"], color=PAL["amber"], marker="D", lw=2.1, label="Price Volatility (EUR/yr)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_lbls, fontsize=8.5)
    axes[1].set_ylabel("Cancelled Allowances (MtCO2)", color=PAL["purple"])
    ax2.set_ylabel("Annual Price Volatility (EUR)", color=PAL["amber"])
    axes[1].set_title("B. MSR Invalidation Volume vs Price Volatility")
    fig.suptitle("EU ETS Market Stability Reserve (MSR) Tightening & Volatility Trade-Off", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig2_msr_green_paradox.png")
    plt.close(fig)


def make_fig3(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "rational_vs_myopic.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    combos = [
        ("Rational MFG", "No MSR", PAL["blue"], "o", "--"),
        ("Rational MFG", "EU MSR 24%", PAL["teal"], "^", "-"),
        ("Myopic Backward-Looking", "No MSR", PAL["amber"], "s", "--"),
        ("Myopic Backward-Looking", "EU MSR 24%", PAL["red"], "D", "-"),
    ]
    for beh, msr, col, mk, ls in combos:
        s = df[(df["behavior"] == beh) & (df["msr"] == msr)].sort_values("vol_scale")
        lbl = f"{beh.split()[0]} ({msr})"
        axes[0].errorbar(s["vol_scale"], s["price_vol"], yerr=s["price_vol_ci95"], color=col, marker=mk, ls=ls, lw=1.9, capsize=3, label=lbl)
        axes[1].errorbar(s["vol_scale"], s["total_cost"], yerr=s["total_cost_ci95"], color=col, marker=mk, ls=ls, lw=1.9, capsize=3, label=lbl)
    axes[0].set_xlabel("Emissions Volatility Multiplier")
    axes[0].set_ylabel("Annual Carbon Price Volatility (EUR)")
    axes[0].set_title("A. Boom-Bust Volatility: Myopic vs Rational MFG")
    axes[0].legend(loc="upper left")
    axes[1].set_xlabel("Emissions Volatility Multiplier")
    axes[1].set_ylabel("Expected Total Abatement + Penalty Cost")
    axes[1].set_title("B. Welfare Cost of Myopic Emissions Control")
    axes[1].legend(loc="upper left")
    fig.suptitle("Rational-Expectations MFG vs Myopic Firms Under Volatility Shocks", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig3_rational_vs_myopic.png")
    plt.close(fig)


def make_fig4(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "cbam_leakage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    for reg, col, mk in [("Baseline Cap", PAL["gray"], "o"), ("Tight Cap (-15%)", PAL["blue"], "s"), ("Aggressive Cap (-30%)", PAL["red"], "^")]:
        s = df[df["cap_regime"] == reg].sort_values("cbam_coverage")
        axes[0].errorbar(s["cbam_coverage"] * 100, s["leakage_rate_mean"] * 100, yerr=s["leakage_rate_ci95"] * 100, color=col, marker=mk, lw=2.0, capsize=3, label=reg)
        axes[1].errorbar(s["cbam_coverage"] * 100, s["net_global_abate_mean"], yerr=s["net_global_abate_ci95"], color=col, marker=mk, lw=2.0, capsize=3, label=reg)
    axes[0].set_xlabel("CBAM Border Tariff Coverage (%)")
    axes[0].set_ylabel("Carbon Leakage Rate (%)")
    axes[0].set_title("A. Carbon Leakage Under Unilateral Cap Tightening")
    axes[0].legend(loc="upper right")
    axes[1].set_xlabel("CBAM Border Tariff Coverage (%)")
    axes[1].set_ylabel("Net Global Abatement (MtCO2)")
    axes[1].set_title("B. Net Global Emissions Reduction With CBAM")
    axes[1].legend(loc="lower right")
    fig.suptitle("Carbon Leakage & Carbon Border Adjustment Mechanism (CBAM)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig4_cbam_leakage.png")
    plt.close(fig)


def make_fig5(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "neural_vs_hjb_dp.csv").sort_values("e_sigma")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(df))
    w = 0.26
    axes[0].bar(x - w, df["hjb_dp_exact_cost"], width=w, color=PAL["teal"], label="Exact C++17 HJB DP")
    axes[0].bar(x, df["neural_cost_mean"], yerr=df["neural_cost_ci95"], width=w, color=PAL["purple"], capsize=3, label="PyTorch Neural Policy")
    axes[0].bar(x + w, df["static_foc_cost"], width=w, color=PAL["amber"], label="Static FOC Baseline")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"σ={s:g}" for s in df["e_sigma"]])
    axes[0].set_ylabel("Expected Discounted Firm Cost")
    axes[0].set_title("A. Firm Abatement Cost Across Emissions Uncertainty")
    axes[0].legend(loc="upper left")

    axes[1].plot(df["e_sigma"], df["neural_gap_pct"], color=PAL["purple"], marker="o", lw=2.1, label="PyTorch Neural Policy Gap %")
    axes[1].plot(df["e_sigma"], df["static_gap_pct"], color=PAL["amber"], marker="s", lw=2.1, label="Static FOC Gap %")
    axes[1].axhline(0.0, color=PAL["navy"], ls=":", lw=1.0)
    axes[1].set_xlabel("Emissions Shock Std Dev σ")
    axes[1].set_ylabel("Suboptimality Gap vs Exact HJB DP (%)")
    axes[1].set_title("B. Amortized Neural Controller Optimality Gap")
    axes[1].legend(loc="best")
    fig.suptitle("PyTorch Differentiable Abatement Policy vs Exact C++17 HJB DP", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig5_neural_vs_hjb.png")
    plt.close(fig)


def make_fig6(r: Path, out: Path) -> None:
    bm = pd.read_csv(r / "cpp_benchmark.csv")
    peak = bm.sort_values("size").groupby("kernel", as_index=False).last()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    y = np.arange(len(peak))
    bars = axes[0].barh(y, peak["speedup"], color=PAL["teal"], height=0.56)
    for b, sp in zip(bars, peak["speedup"]):
        axes[0].text(sp * 1.05, b.get_y() + b.get_height() / 2.0, f"{sp:.1f}×", va="center", fontweight="bold", fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r.kernel}\n(N={int(r.size):,})" for r in peak.itertuples()], fontsize=8.4)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1.0, max(peak["speedup"]) * 2.8)
    axes[0].set_xlabel("Speedup: Native C++17 vs Pure Python (×, log)")
    axes[0].set_title("A. Native C++17 Computational Speedup")

    axes[1].barh(y - 0.16, peak["python_ms"], height=0.32, color=PAL["red"], alpha=0.8, label="Pure Python (ms)")
    axes[1].barh(y + 0.16, peak["cpp_ms"], height=0.32, color=PAL["teal"], label="Native C++17 (ms)")
    axes[1].set_xscale("log")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(peak))
    axes[1].set_xlabel("Wall-Clock Runtime (ms, log scale)")
    axes[1].set_title("B. Wall-Clock Latency Comparison")
    axes[1].legend(loc="lower right")
    fig.subplots_adjust(wspace=0.18)
    fig.suptitle("Native C++17 MFG / HJB / Stochastic ETS Systems Performance", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig6_cpp_scaling.png")
    plt.close(fig)


def make_dashboard(r: Path, dash_path: Path) -> None:
    dash_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((r / "summary.json").read_text(encoding="utf-8"))
    cv = pd.read_csv(r / "mfg_convergence.csv")
    gp = pd.read_csv(r / "msr_green_paradox.csv")
    rm = pd.read_csv(r / "rational_vs_myopic.csv")
    cb = pd.read_csv(r / "cbam_leakage.csv")
    nn = pd.read_csv(r / "neural_vs_hjb_dp.csv")
    bm = pd.read_csv(r / "cpp_benchmark.csv").sort_values("size").groupby("kernel", as_index=False).last()

    payload = {
        "cv": cv[cv["iter"] <= 100][["method", "iter", "residual"]].round(5).to_dict(orient="records"),
        "gp": gp[["scenario", "eq_price_t0", "price_p95_mean", "total_cancelled_mt"]].round(2).to_dict(orient="records"),
        "rm": rm[["vol_scale", "behavior", "msr", "price_vol", "total_cost"]].round(2).to_dict(orient="records"),
        "cb": cb[["cap_regime", "cbam_coverage", "leakage_rate_mean", "net_global_abate_mean"]].round(4).to_dict(orient="records"),
        "nn": nn[["e_sigma", "hjb_dp_exact_cost", "neural_cost_mean", "static_foc_cost"]].round(2).to_dict(orient="records"),
        "bm": bm[["kernel", "speedup"]].round(2).to_dict(orient="records"),
    }
    fp_gap = meta["exp1"]["methods"]["Fictitious Play (1/(k+3))"]["fwt_gap_pct"]
    eu_row = gp[gp["scenario"] == "EU ETS MSR 24% + Cancel"].iloc[0]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>carbon-ets-mfg-equilibrium — Interactive Analytics Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --accent:#14b8a6; --blue:#38bdf8; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:20px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ font-size:1.45rem; color:#f8fafc; }}
  .sub {{ color:var(--muted); font-size:0.86rem; margin-top:4px; }}
  .badge {{ background:#0f2942; color:var(--blue); border:1px solid #1e3a5f; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:0.74rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:1.3rem; font-weight:700; color:#f8fafc; margin-top:3px; }}
  .kpi .hint {{ font-size:0.74rem; color:var(--accent); margin-top:2px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .plot {{ width:100%; height:335px; }}
  footer {{ margin-top:18px; color:var(--muted); font-size:0.78rem; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>carbon-ets-mfg-equilibrium</h1>
      <div class="sub">Mean-Field Game Cap-and-Trade Carbon Markets, EU ETS MSR, CBAM Leakage &amp; C++17 HJB DP | Nguyen Viet Truong Toan (HUIT)</div>
    </div>
    <span class="badge">Backend: {meta['backend'].upper()} &bull; {meta['n_seeds']} seeds &times; {meta['n_paths_per_seed']:,} paths</span>
  </header>
  <section class="kpis">
    <div class="kpi"><div class="lbl">First Welfare Gap</div><div class="val">{fp_gap:+.3f}%</div><div class="hint">MFG vs Social Planner QP</div></div>
    <div class="kpi"><div class="lbl">EU MSR 24% Year-0 Price</div><div class="val">€{eu_row['eq_price_t0']:.1f}</div><div class="hint">Cancelled: {eu_row['total_cancelled_mt']:.1f} Mt</div></div>
    <div class="kpi"><div class="lbl">Peak C++17 Speedup</div><div class="val">{meta['exp5']['max_speedup']:.1f}&times;</div><div class="hint">vs Pure-Python mirror</div></div>
    <div class="kpi"><div class="lbl">Runtime (Full)</div><div class="val">{meta['elapsed_seconds']:.1f}s</div><div class="hint">C++17 + PyTorch</div></div>
  </section>
  <section class="grid">
    <div class="card"><div id="p1" class="plot"></div></div>
    <div class="card"><div id="p2" class="plot"></div></div>
    <div class="card"><div id="p3" class="plot"></div></div>
    <div class="card"><div id="p4" class="plot"></div></div>
    <div class="card"><div id="p5" class="plot"></div></div>
    <div class="card"><div id="p6" class="plot"></div></div>
  </section>
  <footer>All metrics computed from live C++17/PyTorch/SciPy experiment CSVs &bull; Plotly CDN (&lt; 300 KB).</footer>
</div>
<script>
const D = {json.dumps(payload, separators=(',', ':'))};
const L = (t, x, y) => ({{ title:{{text:t,font:{{color:'#f1f5f9',size:13}}}}, paper_bgcolor:'#111827', plot_bgcolor:'#0f172a', font:{{color:'#cbd5e1',size:11}}, margin:{{l:58,r:20,t:42,b:46}}, xaxis:{{title:x,gridcolor:'#1e293b'}}, yaxis:{{title:y,gridcolor:'#1e293b'}}, legend:{{bgcolor:'rgba(17,24,39,0.75)',font:{{size:10}}}} }});
const C = {{ responsive:true, displayModeBar:false }};

const ms = [...new Set(D.cv.map(r=>r.method))];
Plotly.newPlot('p1', ms.map(m=>{{ const s=D.cv.filter(r=>r.method===m); return {{type:'scatter',mode:'lines',name:m,x:s.map(r=>r.iter),y:s.map(r=>Math.max(r.residual,1e-6))}}; }}), Object.assign(L('MFG Convergence: Cobweb vs Fictitious Play','Iteration','Residual (log)'),{{yaxis:{{type:'log',gridcolor:'#1e293b',title:'Residual'}}}}), C);

Plotly.newPlot('p2', [
  {{type:'bar',name:'Year-0 Price',x:D.gp.map(r=>r.scenario),y:D.gp.map(r=>r.eq_price_t0),marker:{{color:'#38bdf8'}}}},
  {{type:'bar',name:'P95 Spike',x:D.gp.map(r=>r.scenario),y:D.gp.map(r=>r.price_p95_mean),marker:{{color:'#f87171'}}}}
], Object.assign(L('EU ETS MSR Green-Paradox Price Spike','MSR Scenario','EUR / tCO2'),{{barmode:'group'}}), C);

const r1 = D.rm.filter(r=>r.behavior==='Rational MFG' && r.msr==='EU MSR 24%');
const r2 = D.rm.filter(r=>r.behavior.startsWith('Myopic') && r.msr==='EU MSR 24%');
Plotly.newPlot('p3', [
  {{type:'scatter',mode:'lines+markers',name:'Rational MFG (MSR)',x:r1.map(r=>r.vol_scale),y:r1.map(r=>r.price_vol),line:{{color:'#14b8a6',width:2}}}},
  {{type:'scatter',mode:'lines+markers',name:'Myopic (MSR)',x:r2.map(r=>r.vol_scale),y:r2.map(r=>r.price_vol),line:{{color:'#f87171',width:2}}}}
], L('Price Volatility: Rational vs Myopic','Volatility Multiplier','Price Vol (EUR)'), C);

const regs = [...new Set(D.cb.map(r=>r.cap_regime))];
Plotly.newPlot('p4', regs.map(g=>{{ const s=D.cb.filter(r=>r.cap_regime===g); return {{type:'scatter',mode:'lines+markers',name:g,x:s.map(r=>r.cbam_coverage*100),y:s.map(r=>r.leakage_rate_mean*100)}}; }}), L('CBAM Carbon Leakage Mitigation','CBAM Coverage (%)','Leakage Rate (%)'), C);

Plotly.newPlot('p5', [
  {{type:'bar',name:'Exact HJB DP',x:D.nn.map(r=>'σ='+r.e_sigma),y:D.nn.map(r=>r.hjb_dp_exact_cost),marker:{{color:'#14b8a6'}}}},
  {{type:'bar',name:'PyTorch Neural',x:D.nn.map(r=>'σ='+r.e_sigma),y:D.nn.map(r=>r.neural_cost_mean),marker:{{color:'#a78bfa'}}}},
  {{type:'bar',name:'Static FOC',x:D.nn.map(r=>'σ='+r.e_sigma),y:D.nn.map(r=>r.static_foc_cost),marker:{{color:'#fbbf24'}}}}
], Object.assign(L('PyTorch Neural Policy vs Exact HJB DP','Emissions σ','Expected Cost'),{{barmode:'group'}}), C);

Plotly.newPlot('p6', [{{type:'bar',orientation:'h',y:D.bm.map(r=>r.kernel),x:D.bm.map(r=>r.speedup),text:D.bm.map(r=>r.speedup.toFixed(1)+'×'),textposition:'outside',marker:{{color:'#14b8a6'}}}}], Object.assign(L('Native C++17 vs Python Speedup','Speedup (log)',''),{{xaxis:{{type:'log',gridcolor:'#1e293b',title:'Speedup (×)'}},margin:{{l:160,r:45,t:42,b:44}}}}), C);
</script>
</body>
</html>
"""
    dash_path.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {dash_path} ({dash_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=str, default="reports")
    parser.add_argument("--dashboard", type=str, default="dashboard/index.html")
    args = parser.parse_args()
    rep = Path(args.reports)
    fdir = rep / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    make_fig1(rep, fdir)
    make_fig2(rep, fdir)
    make_fig3(rep, fdir)
    make_fig4(rep, fdir)
    make_fig5(rep, fdir)
    make_fig6(rep, fdir)
    if args.reports == "reports":
        make_dashboard(rep, Path(args.dashboard))
    print(f"Rendered 6 PNG figures to {fdir}")


if __name__ == "__main__":
    main()
