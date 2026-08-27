"""M1 — Efficiency Audit: MFU/MBU, the GPU-Util lie, and idle waste (deck §5).

Run: python missions/m1_efficiency_audit.py

YOUR-TURN EXTENSION 2 lives here: MBU-driven right-sizing. Serving is memory-bound,
so the box is chosen on $/TB-s of HBM bandwidth and $/GB-VRAM — not on $/GPU-hr,
and not on peak TFLOPs the workload never touches.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from collections import defaultdict
from missions._common import load_csv, num, catalog_by_type
from finops import metrics

HOURS_PER_MONTH = 24 * 30
MBU_TARGET = 0.60   # what a well-tuned serving stack should reach on HBM
MFU_TARGET = 0.45   # what a well-tuned training stack should reach on tensor cores
VRAM_HEADROOM = 1.10  # KV-cache growth + fragmentation margin
ACTIVE_UTIL_PCT = 10.0  # below this the interval is idle, not a sizing signal


def _p95(values):
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]


def catalog_efficiency() -> list[dict]:
    """Cost per unit of the three things a GPU actually sells: VRAM, bandwidth, FLOPs."""
    rows = []
    for gtype, c in catalog_by_type().items():
        od = num(c["on_demand_hr"])
        hbm = num(c["hbm_gb"])
        bw = num(c["peak_bw_tbs"])
        tf = num(c["peak_tflops_fp16"])
        rows.append({
            "gpu_type": gtype, "on_demand_hr": od, "hbm_gb": hbm,
            "peak_bw_tbs": bw, "peak_tflops_fp16": tf,
            "usd_per_gb_vram": od / hbm if hbm else 0.0,
            "usd_per_tbs": od / bw if bw else 0.0,
            "usd_per_tflop": od / tf if tf else 0.0,
        })
    return sorted(rows, key=lambda r: r["usd_per_tbs"])


def rightsize(summary: list[dict]) -> list[dict]:
    """Cheapest GPU that still clears each fleet member's *measured* requirements.

    Two hard constraints, both physical rather than financial:
      1. HBM must hold what the workload actually resides in (p95 mem_used + headroom).
         Undersize this and the model does not load at all.
      2. Peak bandwidth must deliver the observed achieved bandwidth at a realistic
         MBU. Undersize this and tok/s falls, so you need more replicas — $/GPU-hr
         drops while $/1M-token rises, which is the trap this whole lab is about.
    A compute floor is applied too, so a compute-bound trainer is not moved onto a
    box that cannot feed its tensor cores.
    """
    cat = catalog_by_type()
    proposals = []
    for s in summary:
        cur = cat[s["gpu_type"]]
        need_vram = s["mem_p95_gb"] * VRAM_HEADROOM
        need_bw = s["achieved_bw_tbs"] / MBU_TARGET if MBU_TARGET else 0.0
        need_tf = s["achieved_tflops"] / MFU_TARGET if MFU_TARGET else 0.0

        fits = [c for c in cat.values()
                if num(c["hbm_gb"]) >= need_vram
                and num(c["peak_bw_tbs"]) >= need_bw
                and num(c["peak_tflops_fp16"]) >= need_tf]
        if not fits:
            continue
        best = min(fits, key=lambda c: num(c["on_demand_hr"]))
        cheapest_any = min(cat.values(), key=lambda c: num(c["on_demand_hr"]))
        cur_hr, new_hr = num(cur["on_demand_hr"]), num(best["on_demand_hr"])

        # Every cheaper box that was rejected, and the constraint that rejected it.
        # This is the whole answer to "why not just take the lowest $/GPU-hr".
        blocked = []
        for c in sorted(cat.values(), key=lambda c: num(c["on_demand_hr"])):
            if num(c["on_demand_hr"]) >= new_hr:
                break
            why = []
            if num(c["hbm_gb"]) < need_vram:
                why.append(f"{num(c['hbm_gb']):.0f}GB VRAM < {need_vram:.0f}GB needed")
            if num(c["peak_bw_tbs"]) < need_bw:
                why.append(f"{num(c['peak_bw_tbs']):.2f} TB-s < {need_bw:.2f} needed")
            if num(c["peak_tflops_fp16"]) < need_tf:
                why.append(f"{num(c['peak_tflops_fp16']):.0f} TFLOPs < {need_tf:.0f} needed")
            blocked.append({"gpu_type": c["gpu_type"], "on_demand_hr": num(c["on_demand_hr"]),
                            "why": "; ".join(why)})
        proposals.append({
            "gpu_id": s["gpu_id"], "workload": s["workload"],
            "current": s["gpu_type"], "proposed": best["gpu_type"],
            "regime": s["regime"], "mbu": s["mbu"], "mfu": s["mfu"],
            "need_vram_gb": round(need_vram, 1), "need_bw_tbs": round(need_bw, 3),
            "need_tflops": round(need_tf, 1),
            "current_monthly": round(cur_hr * HOURS_PER_MONTH),
            "proposed_monthly": round(new_hr * HOURS_PER_MONTH),
            "monthly_savings": round((cur_hr - new_hr) * HOURS_PER_MONTH),
            "savings_pct": round((1 - new_hr / cur_hr) * 100, 1) if cur_hr else 0.0,
            "blocked_cheaper": blocked,
            "cheapest_in_catalog": cheapest_any["gpu_type"],
            "cheapest_rejected_because": (
                "" if best["gpu_type"] == cheapest_any["gpu_type"] else
                (f"{cheapest_any['gpu_type']} has {num(cheapest_any['hbm_gb']):.0f}GB / "
                 f"{num(cheapest_any['peak_bw_tbs']):.2f}TB-s, needs "
                 f"{need_vram:.0f}GB / {need_bw:.2f}TB-s")),
        })
    return proposals


def run(verbose: bool = True) -> dict:
    tel = load_csv("gpu_telemetry.csv")
    cat = catalog_by_type()

    # per-row MFU/MBU, then aggregate per GPU
    agg = defaultdict(lambda: {"util": [], "mfu": [], "mbu": [], "type": None, "idle_hours": 0,
                               "mem": [], "bw": [], "tflops": [], "workload": None})
    for r in tel:
        gtype = r["gpu_type"]
        peak_fp16 = num(cat[gtype]["peak_tflops_fp16"])
        peak_bw = num(cat[gtype]["peak_bw_tbs"])
        mfu = metrics.compute_mfu(num(r["achieved_tflops"]), peak_fp16)
        mbu = metrics.compute_mbu(num(r["achieved_bw_tbs"]), peak_bw)
        a = agg[r["gpu_id"]]
        a["type"] = gtype
        a["workload"] = r["workload"]
        a["util"].append(num(r["gpu_util_pct"]))
        a["mfu"].append(mfu)
        a["mbu"].append(mbu)
        if num(r["gpu_util_pct"]) < ACTIVE_UTIL_PCT:  # effectively idle this interval (1h)
            a["idle_hours"] += 1
        else:  # only busy intervals describe how big a box the work needs
            a["mem"].append(num(r["mem_used_gb"]))
            a["bw"].append(num(r["achieved_bw_tbs"]))
            a["tflops"].append(num(r["achieved_tflops"]))

    summary = []
    for gid, a in agg.items():
        peak_fp16 = num(cat[a["type"]]["peak_tflops_fp16"])
        peak_bw = num(cat[a["type"]]["peak_bw_tbs"])
        ridge = peak_fp16 / peak_bw if peak_bw else 0.0   # FLOP/byte, ~295 for H100
        ach_tf = _p95(a["tflops"])
        ach_bw = _p95(a["bw"])
        intensity = metrics.arithmetic_intensity(ach_tf, ach_bw)
        summary.append({
            "gpu_id": gid, "gpu_type": a["type"], "workload": a["workload"],
            "gpu_util_pct": round(sum(a["util"]) / len(a["util"]), 1),
            "mfu": round(sum(a["mfu"]) / len(a["mfu"]), 3),
            "mbu": round(sum(a["mbu"]) / len(a["mbu"]), 3),
            "idle_hours": a["idle_hours"],
            "mem_p95_gb": round(_p95(a["mem"]), 1),
            "achieved_tflops": round(ach_tf, 1),
            "achieved_bw_tbs": round(ach_bw, 3),
            "intensity": round(intensity, 1), "ridge_point": round(ridge, 1),
            "regime": metrics.roofline_regime(intensity, ridge),
        })

    lies = metrics.flag_util_lies(summary)
    idle_waste = 0.0
    for s in summary:
        on_demand = num(cat[s["gpu_type"]]["on_demand_hr"])
        idle_waste += metrics.idle_waste_usd(s["idle_hours"], on_demand)

    catalog_eff = catalog_efficiency()
    proposals = rightsize(summary)
    moves = [p for p in proposals if p["proposed"] != p["current"] and p["monthly_savings"] > 0]
    rightsize_monthly = sum(p["monthly_savings"] for p in moves)

    if verbose:
        print("== M1 Efficiency Audit ==")
        print(f"{'GPU':14}{'type':7}{'util%':>7}{'MFU':>7}{'MBU':>7}{'idle_h':>8}"
              f"{'FLOP/byte':>11}{'ridge':>8}  regime")
        for s in sorted(summary, key=lambda x: x["mfu"]):
            print(f"{s['gpu_id']:14}{s['gpu_type']:7}{s['gpu_util_pct']:>7}{s['mfu']:>7}"
                  f"{s['mbu']:>7}{s['idle_hours']:>8}{s['intensity']:>11}{s['ridge_point']:>8}"
                  f"  {s['regime']}")
        print(f"\nGPU-Util LIES (util>=90% but MFU<30%): {[l['gpu_id'] for l in lies]}")
        print(f"Idle waste (1 day): ${idle_waste:,.2f}  ->  ${idle_waste*30:,.0f}/month")

        print("\n-- catalog efficiency: what a GPU-hour actually buys --")
        print(f"{'gpu':8}{'$/hr':>8}{'HBM_GB':>8}{'$/GB-VRAM':>11}{'TB/s':>7}"
              f"{'$/TB-s':>9}{'TFLOPs':>8}{'$/TFLOP':>10}")
        for c in catalog_eff:
            print(f"{c['gpu_type']:8}{c['on_demand_hr']:>8.2f}{c['hbm_gb']:>8.0f}"
                  f"{c['usd_per_gb_vram']:>11.4f}{c['peak_bw_tbs']:>7.2f}"
                  f"{c['usd_per_tbs']:>9.3f}{c['peak_tflops_fp16']:>8.0f}"
                  f"{c['usd_per_tflop']:>10.5f}")

        print("\n-- MBU-driven right-sizing (measured requirement -> cheapest box that clears it) --")
        print(f"{'GPU':14}{'cur':7}{'MBU':>6}{'need_GB':>9}{'need_TB/s':>11}{'need_TF':>9}"
              f"{'->':>4} {'proposed':10}{'save/mo':>10}{'save%':>7}")
        for p in proposals:
            arrow = "->" if p["proposed"] != p["current"] else "="
            print(f"{p['gpu_id']:14}{p['current']:7}{p['mbu']:>6}{p['need_vram_gb']:>9}"
                  f"{p['need_bw_tbs']:>11}{p['need_tflops']:>9}{arrow:>4} {p['proposed']:10}"
                  f"{p['monthly_savings']:>10,}{p['savings_pct']:>7.1f}")
        print(f"\nright-sizing opportunity: ${rightsize_monthly:,}/month across {len(moves)} GPU(s)")
        print("")
        print("-- why not simply the lowest $/GPU-hr? cheaper boxes and what blocked them --")
        for p in proposals:
            if not p["blocked_cheaper"]:
                print(f"  {p['gpu_id']:14} already on the cheapest box clearing its requirement")
                continue
            b = p["blocked_cheaper"][-1]   # the closest call: priciest box still rejected
            print(f"  {p['gpu_id']:14} rejects {b['gpu_type']:7} (${b['on_demand_hr']:.2f}/hr, "
                  f"{len(p['blocked_cheaper'])} cheaper box(es) rejected): {b['why']}")
        print("  A box that cannot hold the weights, or cannot feed the decoder, needs more")
        print("  replicas to serve the same traffic: $/GPU-hr falls while $/1M-token rises.")
        print("  Decode is memory-bound (see the regime column) - shop on $/TB-s, not $/GPU-hr.")

    return {"summary": summary, "lies": lies, "idle_waste_daily": round(idle_waste, 2),
            "catalog_efficiency": catalog_eff, "rightsize": proposals,
            "rightsize_moves": moves, "rightsize_monthly": rightsize_monthly}


if __name__ == "__main__":
    run()
