"""M3 — Purchasing Strategy: break-even, tier choice, spot-checkpoint sim (deck §4).

Run: python missions/m3_purchasing.py

YOUR-TURN EXTENSION 1 lives here: the mission now runs the *documented* policy
(`pricing.recommend_tier`) and the price-aware one (`pricing.recommend_tier_v2`)
side by side, so the change in savings is measured rather than asserted.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from missions._common import load_csv, num, catalog_by_type
from finops import pricing

DAYS = 30
DUTY_GRID = (0.10, 0.25, 0.50, 0.60, 0.75, 1.00)


def _baseline_policy_cost(job, c):
    """The original policy, reproduced verbatim, as the thing we measure against.

    It carries two flaws worth naming: a flat 45% reserved discount for every GPU
    type, and reserved priced at hours *used* rather than the 24/7 capacity you
    actually commit to.
    """
    ngpu = int(num(job["num_gpus"]))
    hpd = num(job["hours_per_day"])
    interruptible = bool(int(num(job["interruptible"])))
    used_hours = hpd * DAYS * ngpu
    od = num(c["on_demand_hr"])

    tier = pricing.recommend_tier(hpd, interruptible)
    if tier == "spot":
        cost = pricing.spot_checkpoint_cost(used_hours, num(c["spot_hr"]), od)["spot_cost"]
    elif tier == "reserved":
        cost = used_hours * num(c["reserved_3yr_hr"])   # bills only the hours used
    else:
        cost = used_hours * od
    return tier, cost


def tier_matrix():
    """Tier recommendation as a matrix: GPU type x duty cycle x interruptible."""
    cat = catalog_by_type()
    out = []
    for gtype, c in cat.items():
        od = num(c["on_demand_hr"])
        row = {
            "gpu_type": gtype,
            "interrupt_rate": pricing.interrupt_rate_for(gtype),
            "spot_be_rate": pricing.spot_break_even_interrupt_rate(num(c["spot_hr"]), od),
            "disc_3yr": pricing.effective_discount(od, num(c["reserved_3yr_hr"])),
            "disc_1yr": pricing.effective_discount(od, num(c["reserved_1yr_hr"])),
            "steady": {}, "interruptible": {},
        }
        row["be_duty_3yr"] = pricing.break_even_utilization(row["disc_3yr"])
        for duty in DUTY_GRID:
            for intr, key in ((False, "steady"), (True, "interruptible")):
                d = pricing.recommend_tier_v2(
                    hours_per_day=duty * 24.0, interruptible=intr,
                    on_demand_hr=od, spot_hr=num(c["spot_hr"]),
                    reserved_1yr_hr=num(c["reserved_1yr_hr"]),
                    reserved_3yr_hr=num(c["reserved_3yr_hr"]),
                    num_gpus=1, days=DAYS, gpu_type=gtype)
                row[key][duty] = d["choice"]
        out.append(row)
    return out


def _short(choice):
    return {"on_demand": "od", "spot": "spot",
            "reserved_1yr": "r1yr", "reserved_3yr": "r3yr"}.get(choice, choice)


def run(verbose: bool = True) -> dict:
    jobs = load_csv("workloads.csv")
    cat = catalog_by_type()
    on_demand_monthly = optimized_monthly = baseline_policy_monthly = 0.0
    recs = []
    for j in jobs:
        gtype = j["gpu_type"]
        ngpu = int(num(j["num_gpus"]))
        hpd = num(j["hours_per_day"])
        days = int(num(j["days"]))
        interruptible = bool(int(num(j["interruptible"])))
        c = cat[gtype]
        od = num(c["on_demand_hr"])
        on_demand_cost = hpd * DAYS * ngpu * od

        old_tier, old_cost = _baseline_policy_cost(j, c)
        d = pricing.recommend_tier_v2(
            hours_per_day=hpd, interruptible=interruptible,
            on_demand_hr=od, spot_hr=num(c["spot_hr"]),
            reserved_1yr_hr=num(c["reserved_1yr_hr"]),
            reserved_3yr_hr=num(c["reserved_3yr_hr"]),
            num_gpus=ngpu, days=DAYS, gpu_type=gtype)

        on_demand_monthly += on_demand_cost
        optimized_monthly += d["monthly_cost"]
        baseline_policy_monthly += old_cost
        recs.append({
            "job_id": j["job_id"], "gpu_type": gtype, "num_gpus": ngpu,
            "hours_per_day": hpd, "days": days, "interruptible": interruptible,
            "tier": d["tier"], "term": d["term"], "choice": d["choice"],
            "on_demand": round(on_demand_cost), "optimized": round(d["monthly_cost"]),
            "old_tier": old_tier, "old_optimized": round(old_cost),
            "duty": d["duty"], "interrupt_rate": d["interrupt_rate"],
            "spot_break_even_rate": d["spot_break_even_rate"],
            "options": d["options"], "reason": d["reason"],
        })

    savings = on_demand_monthly - optimized_monthly
    savings_pct = savings / on_demand_monthly * 100 if on_demand_monthly else 0.0
    old_savings_pct = ((on_demand_monthly - baseline_policy_monthly) / on_demand_monthly * 100
                       if on_demand_monthly else 0.0)
    matrix = tier_matrix()

    if verbose:
        print("== M3 Purchasing Strategy ==")
        print(f"break-even utilization @ the flat 45% assumption = "
              f"{pricing.break_even_utilization(0.45):.0%}  (per-type reality below)")
        print(f"{'job':18}{'gpu':7}{'duty':>6}{'old tier':>11}{'old $':>10}"
              f"{'new tier':>13}{'new $':>10}{'on-demand':>11}")
        for r in recs:
            new_tier = r["tier"] + (f"-{r['term']}" if r["term"] else "")
            print(f"{r['job_id']:18}{r['gpu_type']:7}{r['duty']:>6.2f}{r['old_tier']:>11}"
                  f"{r['old_optimized']:>10,}{new_tier:>13}{r['optimized']:>10,}"
                  f"{r['on_demand']:>11,}")
        print(f"\nmonthly on-demand      : ${on_demand_monthly:,.0f}")
        print(f"policy v1 (documented) : ${baseline_policy_monthly:,.0f}  "
              f"({old_savings_pct:.1f}% saved)")
        print(f"policy v2 (price-aware): ${optimized_monthly:,.0f}  "
              f"({savings_pct:.1f}% saved)")
        print(f"delta v2 - v1          : ${optimized_monthly - baseline_policy_monthly:+,.0f}"
              f"  ({savings_pct - old_savings_pct:+.1f} pp)")
        print("  v1 looks better only because it prices a reservation at hours *used*.")
        print("  A commitment bills 24/7 - that is precisely what break-even utilization means.")

        print("\n-- per-job decision (v2) --")
        for r in recs:
            opts = "  ".join(f"{_short(k)}=${v:,.0f}"
                             for k, v in sorted(r["options"].items(), key=lambda x: x[1]))
            print(f"  {r['job_id']:18} {r['reason']}")
            print(f"  {'':18} priced: {opts}")

        print("\n-- tier matrix: GPU type x duty cycle x interruptible (30-day window) --")
        head = "".join(f"{d:>7.0%}" for d in DUTY_GRID)
        print(f"{'gpu':8}{'intr/h':>8}{'spotBE':>8}{'3yr':>7}{'1yr':>7}{'BEduty':>8}"
              f"   steady{head}")
        for m in matrix:
            cells = "".join(f"{_short(m['steady'][d]):>7}" for d in DUTY_GRID)
            print(f"{m['gpu_type']:8}{m['interrupt_rate']:>8.0%}{m['spot_be_rate']:>8.0%}"
                  f"{m['disc_3yr']:>7.1%}{m['disc_1yr']:>7.1%}{m['be_duty_3yr']:>8.0%}"
                  f"         {cells}")
        print(f"{'':46} interruptible")
        for m in matrix:
            cells = "".join(f"{_short(m['interruptible'][d]):>7}" for d in DUTY_GRID)
            print(f"{m['gpu_type']:8}{'':38}         {cells}")
        print("  od = on-demand, r3yr / r1yr = reserved term, spot = checkpointed spot")

    return {"recommendations": recs, "on_demand_monthly": round(on_demand_monthly),
            "optimized_monthly": round(optimized_monthly), "savings_pct": round(savings_pct, 1),
            "baseline_policy_monthly": round(baseline_policy_monthly),
            "baseline_policy_savings_pct": round(old_savings_pct, 1),
            "tier_matrix": matrix}


if __name__ == "__main__":
    run()
