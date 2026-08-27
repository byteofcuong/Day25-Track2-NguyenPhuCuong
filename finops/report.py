"""Report assembly — the lab's deliverable: baseline vs optimized + savings chart."""
from __future__ import annotations


def build_report(baseline_usd: float, optimized_usd: float, levers: dict,
                 sustainability: dict | None = None, period: str = "monthly",
                 unit_economics: dict | None = None,
                 lever_notes: dict | None = None,
                 regions: list | None = None,
                 sections: list | None = None) -> str:
    """Return a markdown cost-optimization report.

    The first five arguments are the original contract and produce the original
    document. The rest are optional and only add sections:
      unit_economics  {"baseline_per_m","optimized_per_m","tokens"} -> $/1M-token table
      lever_notes     {lever name: short note} -> extra column on the lever table
      regions         rows from M6 -> the region comparison table
      sections        [(title, markdown_body), ...] -> appended analysis sections
    """
    savings = baseline_usd - optimized_usd
    pct = (savings / baseline_usd * 100.0) if baseline_usd > 0 else 0.0
    lines = [
        "# NimbusAI — GPU Cost Optimization Report",
        "",
        f"**Period:** {period}  ",
        f"**Baseline spend:** ${baseline_usd:,.0f}  ",
        f"**Optimized spend:** ${optimized_usd:,.0f}  ",
        f"**Projected savings:** ${savings:,.0f}  (**{pct:.0f}%**)",
        "",
    ]

    if unit_economics:
        b = unit_economics.get("baseline_per_m", 0.0)
        o = unit_economics.get("optimized_per_m", 0.0)
        drop = unit_economics.get("savings_pct")
        if drop is None:
            drop = (1 - o / b) * 100 if b else 0.0
        lines += [
            "## Unit economics — the number that matters",
            "",
            "`$/GPU-hr` says what you pay. `$/1M-token` says what you got for it.",
            "",
            "| Metric | Baseline | Optimized | Change |",
            "|---|---:|---:|---:|",
            f"| $/1M-token | ${b:,.3f} | ${o:,.3f} | **-{drop:.1f}%** |",
            f"| Inference spend / day | ${unit_economics.get('baseline_daily', 0):,.2f} | "
            f"${unit_economics.get('optimized_daily', 0):,.2f} | "
            f"-${unit_economics.get('baseline_daily', 0) - unit_economics.get('optimized_daily', 0):,.2f} |",
            f"| Tokens served / day | {unit_economics.get('tokens', 0):,} | "
            f"{unit_economics.get('tokens', 0):,} | unchanged |",
            "",
            "Same tokens out the door, a fifth of the bill — which is the point: the",
            "savings come from *how* the tokens are served, not from serving fewer.",
            "",
        ]

    lines += [
        "## Savings by lever",
        "",
    ]
    if lever_notes:
        lines += ["| Lever | Savings (USD) | % of baseline | How |", "|---|---:|---:|---|"]
        for name, amount in levers.items():
            share = amount / baseline_usd * 100 if baseline_usd else 0.0
            lines.append(f"| {name} | ${amount:,.0f} | {share:.1f}% | {lever_notes.get(name, '')} |")
    else:
        lines += ["| Lever | Savings (USD) |", "|---|---|"]
        for name, amount in levers.items():
            lines.append(f"| {name} | ${amount:,.0f} |")
    lines.append("")

    if sustainability:
        lines += [
            "## Sustainability",
            "",
            f"- Energy per query: {sustainability.get('wh_per_query', 0):.2f} Wh",
            f"- Carbon per query: {sustainability.get('carbon_g', 0):.3f} gCO2e",
            f"- Lowest-carbon region: {sustainability.get('best_region', 'n/a')}",
        ]
        for extra in sustainability.get("extra_lines", []):
            lines.append(f"- {extra}")
        lines.append("")

    if regions:
        lines += [
            "### Region comparison (movable / interruptible workloads only)",
            "",
            "| Region | $/kWh | gCO2/kWh | Electricity $/mo | tCO2e/mo | RTT ms |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in sorted(regions, key=lambda x: x.get("balance_score", 0)):
            lines.append(
                f"| {r['region']} | {r['usd_per_kwh']:.3f} | {r['gco2_per_kwh']} | "
                f"${r['energy_usd']:,.0f} | {r['kg_co2e'] / 1000:.2f} | {r['latency_ms']} |")
        lines.append("")

    for title, body in (sections or []):
        lines += [f"## {title}", "", body.strip(), ""]

    lines += ["_Figures are June-2026 as-of snapshots; re-baseline before acting._"]
    return "\n".join(lines)


def savings_waterfall(levers: dict, path: str, baseline_usd: float | None = None,
                      optimized_usd: float | None = None,
                      title: str = "GPU cost: baseline to optimized") -> str:
    """Write the savings chart PNG. Returns the path. No-op if matplotlib absent.

    With `baseline_usd` supplied this is a true waterfall — a baseline column, one
    floating step down per lever, and the optimized column — so the chart shows how
    the spend is dismantled rather than just how big each lever is.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""

    names = list(levers.keys())
    vals = [levers[n] for n in names]

    if baseline_usd is None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(names, vals, color="#2e548a")
        ax.set_ylabel("Savings (USD / month)")
        ax.set_title("GPU cost savings by FinOps lever")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return path

    if optimized_usd is None:
        optimized_usd = baseline_usd - sum(vals)

    labels = ["Baseline"] + names + ["Optimized"]
    bottoms, heights, colors = [0.0], [baseline_usd], ["#37474f"]
    running = baseline_usd
    for v in vals:
        bottoms.append(running - v)
        heights.append(v)
        colors.append("#c0603f")
        running -= v
    bottoms.append(0.0)
    heights.append(optimized_usd)
    colors.append("#2e7d5b")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(range(len(labels)), heights, bottom=bottoms, color=colors, width=0.62)

    # connectors between steps, so the eye follows the descent
    for i in range(len(labels) - 1):
        level = baseline_usd if i == 0 else bottoms[i]   # running total after bar i
        ax.plot([i + 0.31, i + 0.69], [level, level],
                color="#90a4ae", lw=1, ls="--", zorder=0)

    for i, b in enumerate(bars):
        v = heights[i]
        label = f"${v:,.0f}" if i in (0, len(labels) - 1) else f"-${v:,.0f}"
        ax.text(b.get_x() + b.get_width() / 2, bottoms[i] + v + baseline_usd * 0.015,
                label, ha="center", va="bottom", fontsize=9,
                fontweight="bold" if i in (0, len(labels) - 1) else "normal")

    pct = (baseline_usd - optimized_usd) / baseline_usd * 100 if baseline_usd else 0.0
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(" (", "\n(") for l in labels], fontsize=9)
    ax.set_ylabel("USD / month")
    ax.set_title(f"{title} — {pct:.0f}% saved")
    ax.set_ylim(0, baseline_usd * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
