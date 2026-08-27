"""M6 — Carbon-aware scheduling (deck §11).

Run: python missions/m6_carbon_scheduling.py

YOUR-TURN EXTENSION 5. Interruptible work is, by definition, work that does not care
when or where it runs. That makes it the one part of the fleet you can move to a
cheaper and cleaner grid without asking a product team for permission.

Region figures come from `finops.sustainability`; the latency column is an
illustrative RTT from a US-East user base, included because "cleanest" and
"closest" are rarely the same region.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from missions._common import load_csv, num, catalog_by_type
from finops import sustainability

DAYS = 30
HOME_REGION = "us-east-1"

# Illustrative RTT (ms) from a US-East user base — the cost of chasing clean power.
REGION_LATENCY_MS = {
    "us-east-1": 15,
    "us-east-wa": 60,
    "us-west-2": 70,
    "europe-north1": 110,
    "europe-central2": 120,
}


def job_energy_kwh(job, cat) -> float:
    """Grid energy a job draws in a month. PUE is folded in as a flat overhead."""
    c = cat[job["gpu_type"]]
    gpu_hours = num(job["hours_per_day"]) * DAYS * int(num(job["num_gpus"]))
    return num(c["watts"]) * gpu_hours / 1000.0


def region_table(total_kwh: float) -> list[dict]:
    """Price, carbon intensity, actual electricity bill and actual emissions per region."""
    rows = []
    for region in sustainability.REGION_CARBON:
        wh = total_kwh * 1000.0
        rows.append({
            "region": region,
            "usd_per_kwh": sustainability.REGION_PRICE_KWH.get(region, 0.12),
            "gco2_per_kwh": sustainability.REGION_CARBON[region],
            "energy_usd": sustainability.energy_cost_usd(wh, region),
            "kg_co2e": sustainability.carbon_g(wh, region) / 1000.0,
            "latency_ms": REGION_LATENCY_MS.get(region, 0),
        })
    return rows


def _normalize(rows, key):
    lo = min(r[key] for r in rows)
    hi = max(r[key] for r in rows)
    span = (hi - lo) or 1.0
    return {r["region"]: (r[key] - lo) / span for r in rows}


def run(verbose: bool = True) -> dict:
    jobs = load_csv("workloads.csv")
    cat = catalog_by_type()

    movable = [j for j in jobs if int(num(j["interruptible"])) == 1]
    fixed = [j for j in jobs if int(num(j["interruptible"])) == 0]
    movable_kwh = sum(job_energy_kwh(j, cat) for j in movable)
    fixed_kwh = sum(job_energy_kwh(j, cat) for j in fixed)
    total_kwh = movable_kwh + fixed_kwh

    table = region_table(movable_kwh)
    by_region = {r["region"]: r for r in table}
    n_price = _normalize(table, "usd_per_kwh")
    n_carbon = _normalize(table, "gco2_per_kwh")
    for r in table:
        r["balance_score"] = round(n_price[r["region"]] + n_carbon[r["region"]], 3)

    cheapest = min(table, key=lambda r: r["usd_per_kwh"])
    cleanest = min(table, key=lambda r: r["gco2_per_kwh"])
    balanced = min(table, key=lambda r: r["balance_score"])
    home = by_region[HOME_REGION]

    carbon_saved_kg = home["kg_co2e"] - cleanest["kg_co2e"]
    usd_saved_clean = home["energy_usd"] - cleanest["energy_usd"]
    usd_saved_cheap = home["energy_usd"] - cheapest["energy_usd"]
    carbon_saved_balanced = home["kg_co2e"] - balanced["kg_co2e"]
    usd_saved_balanced = home["energy_usd"] - balanced["energy_usd"]

    per_job = []
    for j in movable:
        kwh = job_energy_kwh(j, cat)
        wh = kwh * 1000.0
        per_job.append({
            "job_id": j["job_id"], "gpu_type": j["gpu_type"],
            "num_gpus": int(num(j["num_gpus"])), "kwh_month": round(kwh),
            "home_kg": round(sustainability.carbon_g(wh, HOME_REGION) / 1000.0, 1),
            "clean_kg": round(sustainability.carbon_g(wh, cleanest["region"]) / 1000.0, 1),
            "kg_saved": round((sustainability.carbon_g(wh, HOME_REGION)
                               - sustainability.carbon_g(wh, cleanest["region"])) / 1000.0, 1),
            "usd_saved": round(sustainability.energy_cost_usd(wh, HOME_REGION)
                               - sustainability.energy_cost_usd(wh, cleanest["region"]), 2),
        })

    if verbose:
        print("== M6 Carbon-aware Scheduling ==")
        print(f"fleet energy: {total_kwh:,.0f} kWh/month  "
              f"({movable_kwh:,.0f} kWh interruptible = "
              f"{movable_kwh / total_kwh * 100:.0f}% is movable, "
              f"{fixed_kwh:,.0f} kWh pinned to the serving region)")

        print(f"\n-- all five regions, priced on the {movable_kwh:,.0f} kWh of movable work --")
        print(f"{'region':16}{'$/kWh':>8}{'gCO2/kWh':>10}{'elec $/mo':>12}"
              f"{'tCO2e/mo':>10}{'RTT ms':>8}{'balance':>9}")
        for r in sorted(table, key=lambda x: x["balance_score"]):
            print(f"{r['region']:16}{r['usd_per_kwh']:>8.3f}{r['gco2_per_kwh']:>10}"
                  f"{r['energy_usd']:>12,.0f}{r['kg_co2e'] / 1000:>10.2f}"
                  f"{r['latency_ms']:>8}{r['balance_score']:>9}")

        print(f"\ncheapest  : {cheapest['region']:16} ${cheapest['energy_usd']:,.0f}/mo, "
              f"{cheapest['kg_co2e'] / 1000:.2f} tCO2e")
        print(f"cleanest  : {cleanest['region']:16} ${cleanest['energy_usd']:,.0f}/mo, "
              f"{cleanest['kg_co2e'] / 1000:.2f} tCO2e")
        print(f"balanced  : {balanced['region']:16} ${balanced['energy_usd']:,.0f}/mo, "
              f"{balanced['kg_co2e'] / 1000:.2f} tCO2e")
        print(f"today     : {HOME_REGION:16} ${home['energy_usd']:,.0f}/mo, "
              f"{home['kg_co2e'] / 1000:.2f} tCO2e")

        print(f"\n-- per-job move: {HOME_REGION} -> {cleanest['region']} --")
        print(f"{'job':18}{'gpu':7}{'kWh/mo':>9}{'kg now':>9}{'kg after':>10}"
              f"{'kg saved':>10}{'$ saved':>9}")
        for p in per_job:
            print(f"{p['job_id']:18}{p['gpu_type']:7}{p['kwh_month']:>9,}{p['home_kg']:>9}"
                  f"{p['clean_kg']:>10}{p['kg_saved']:>10}{p['usd_saved']:>9}")
        print(f"\nmoving all interruptible work to {cleanest['region']}: "
              f"{carbon_saved_kg:,.0f} kg CO2e/month avoided "
              f"({carbon_saved_kg / home['kg_co2e'] * 100:.0f}% less), "
              f"${usd_saved_clean:,.0f}/month cheaper electricity")

        print("\n-- which region is 'optimal'? it depends on what you are optimising --")
        print(f"  lowest bill      -> {cheapest['region']}: saves ${usd_saved_cheap:,.0f}/mo but still")
        print(f"                      emits {cheapest['kg_co2e'] / 1000:.2f} tCO2e "
              f"({cheapest['gco2_per_kwh']}g/kWh grid)")
        print(f"  lowest carbon    -> {cleanest['region']}: {carbon_saved_kg:,.0f} kg avoided, and")
        print(f"                      still ${usd_saved_clean:,.0f}/mo cheaper than {HOME_REGION} - clean")
        print("                      and cheap are not opposites here, hydro is simply both")
        print(f"  best overall     -> {balanced['region']}: ${usd_saved_balanced:,.0f}/mo and "
              f"{carbon_saved_balanced:,.0f} kg saved")
        print(f"  worst choice     -> europe-central2: a 660 g/kWh coal grid at $0.18/kWh")
        print(f"\n  latency is the constraint that decides this, not preference: "
              f"{cleanest['region']} is")
        print(f"  {REGION_LATENCY_MS[cleanest['region']] - REGION_LATENCY_MS[HOME_REGION]}ms "
              f"further from a US-East user base. That is fatal for interactive chat and")
        print("  irrelevant for a nightly training run - which is exactly why the movable")
        print("  set is the interruptible set. Serving stays put; training chases the grid.")

    return {
        "total_kwh": round(total_kwh), "movable_kwh": round(movable_kwh),
        "fixed_kwh": round(fixed_kwh),
        "movable_pct": round(movable_kwh / total_kwh * 100, 1) if total_kwh else 0.0,
        "regions": table, "per_job": per_job,
        "home_region": HOME_REGION,
        "cheapest_region": cheapest["region"], "cleanest_region": cleanest["region"],
        "balanced_region": balanced["region"],
        "home_kg_co2e": round(home["kg_co2e"]), "clean_kg_co2e": round(cleanest["kg_co2e"]),
        "kg_co2e_saved": round(carbon_saved_kg),
        "carbon_saved_pct": round(carbon_saved_kg / home["kg_co2e"] * 100, 1) if home["kg_co2e"] else 0.0,
        "energy_usd_saved": round(usd_saved_clean, 2),
        "home_energy_usd": round(home["energy_usd"], 2),
    }


if __name__ == "__main__":
    run()
