"""M2 — Inference Cost Levers: $/1M-token, batch x cache x cascade (deck §7).

Run: python missions/m2_inference_levers.py

Two YOUR-TURN extensions live here:
  * EXTENSION 3 — prompt caching is gated on `pricing.cache_is_worth_it()`. A cache
    write costs a premium; a prefix that is not re-read before the TTL expires is a
    cost, not a saving. The gate is evaluated per cache group from real read counts.
  * EXTENSION 4 — a reasoning budget. Reasoning traffic is separated out in $, Wh
    and gCO2e, and two capping policies are priced.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from collections import defaultdict
from missions._common import load_csv, num
from finops import pricing, sustainability

# $/1M tokens (input, output) — illustrative 2026.
MODEL_PRICES = {"small": (0.20, 0.40), "large": (3.00, 15.00)}

CACHE_TTL_MIN = 5          # a cache entry must be re-read inside its TTL window
CACHE_WRITE_MULT = 1.25    # writing a cache entry costs a 25% premium
REASONING_OUTPUT_MULT = 6  # data generator gives reasoning traffic 6x the output
REASONING_CAP_TRAFFIC = 0.05   # policy A: at most 5% of requests may reason
REASONING_TRIMMED_MULT = 2     # policy B: keep reasoning, cap the thinking budget


def _window(ts: str) -> int:
    """5-minute bucket index from a '...THH:MM:SS' timestamp."""
    try:
        hh, mm = ts.split("T")[1].split(":")[:2]
        return (int(hh) * 60 + int(mm)) // CACHE_TTL_MIN
    except (IndexError, ValueError):
        return 0


def cache_read_stats(rows) -> dict:
    """Measured re-reads per cached prefix, grouped by the prefix's owner.

    A cache group is (team, project): they share one system prompt / retrieved
    corpus header. Within a TTL window the first request writes the entry and the
    rest read it, so avg_reads = hits/windows - 1. That number — not the cache
    hit rate — is what has to clear the break-even.
    """
    groups = defaultdict(lambda: {"hits": 0, "windows": set(), "cached_tokens": 0})
    for r in rows:
        cached = int(num(r["cached_input_tokens"]))
        if cached <= 0:
            continue
        g = groups[(r["team"], r["project"] or "(untagged)")]
        g["hits"] += 1
        g["windows"].add(_window(r["ts"]))
        g["cached_tokens"] += cached

    out = {}
    for key, g in groups.items():
        writes = max(1, len(g["windows"]))
        avg_reads = g["hits"] / writes - 1.0
        out[key] = {
            "hits": g["hits"], "writes": writes,
            "avg_cache_reads": round(avg_reads, 2),
            "cached_tokens": g["cached_tokens"],
            "worth_it": pricing.cache_is_worth_it(avg_reads, write_cost_mult=CACHE_WRITE_MULT),
        }
    return out


def _energy(rows_subset) -> dict:
    """Wh / gCO2e for a set of requests, using the deck's reasoning multiplier."""
    wh = 0.0
    for r in rows_subset:
        tok = int(num(r["input_tokens"])) + int(num(r["output_tokens"]))
        wh += sustainability.wh_per_query(tok, is_reasoning=bool(int(num(r["is_reasoning"]))))
    return {"wh": wh, "gco2e": sustainability.carbon_g(wh, "us-east-1"),
            "energy_usd": sustainability.energy_cost_usd(wh, "us-east-1")}


def run(verbose: bool = True) -> dict:
    rows = load_csv("token_usage.csv")
    cache_stats = cache_read_stats(rows)

    base_cost = casc_cost = cache_cost = opt_cost = ungated_cost = 0.0
    total_tokens = 0
    cache_skipped_tokens = 0
    for r in rows:
        inp, out = int(num(r["input_tokens"])), int(num(r["output_tokens"]))
        cached_raw = int(num(r["cached_input_tokens"]))
        cached = cached_raw
        is_batch = bool(int(num(r["is_batch"])))
        total_tokens += inp + out

        # EXTENSION 3: only bank the cache discount where re-reads clear break-even.
        key = (r["team"], r["project"] or "(untagged)")
        if not cache_stats.get(key, {}).get("worth_it", False):
            cache_skipped_tokens += cached
            cached = 0

        # BASELINE: naive deployment — everything on the large model, no cache, no batch
        lin, lout = MODEL_PRICES["large"]
        base_cost += pricing.request_cost(inp, out, lin, lout)
        # lever attribution: cascade -> +caching -> +batch
        pin, pout = MODEL_PRICES[r["route_tier"]]
        casc_cost += pricing.request_cost(inp, out, pin, pout)
        cache_cost += pricing.request_cost(inp, out, pin, pout, cached_in=cached)
        opt_cost += pricing.request_cost(inp, out, pin, pout, cached_in=cached, batch=is_batch)
        # counterfactual: what an ungated "cache everything" policy would have billed
        ungated_cost += pricing.request_cost(inp, out, pin, pout, cached_in=cached_raw,
                                             batch=is_batch)

    base_pm = pricing.dollars_per_million(base_cost, total_tokens)
    opt_pm = pricing.dollars_per_million(opt_cost, total_tokens)
    savings_pct = (1 - opt_cost / base_cost) * 100 if base_cost else 0.0
    ungated_savings_pct = (1 - ungated_cost / base_cost) * 100 if base_cost else 0.0
    levers = {
        "cascade (route to small model)": base_cost - casc_cost,
        "prompt caching (gated)": casc_cost - cache_cost,
        "batch API": cache_cost - opt_cost,
    }

    # ---------------- EXTENSION 4: reasoning budget ----------------
    think = [r for r in rows if int(num(r["is_reasoning"])) == 1]
    plain = [r for r in rows if int(num(r["is_reasoning"])) == 0]

    def _cost_of(subset):
        c = 0.0
        for r in subset:
            inp, out = int(num(r["input_tokens"])), int(num(r["output_tokens"]))
            cached = int(num(r["cached_input_tokens"]))
            key = (r["team"], r["project"] or "(untagged)")
            if not cache_stats.get(key, {}).get("worth_it", False):
                cached = 0
            pin, pout = MODEL_PRICES[r["route_tier"]]
            c += pricing.request_cost(inp, out, pin, pout, cached_in=cached,
                                      batch=bool(int(num(r["is_batch"]))))
        return c

    think_cost, plain_cost = _cost_of(think), _cost_of(plain)
    think_tok = sum(int(num(r["input_tokens"])) + int(num(r["output_tokens"])) for r in think)
    e_think, e_plain = _energy(think), _energy(plain)
    e_total_wh = e_think["wh"] + e_plain["wh"]

    # Policy A — cap reasoning to REASONING_CAP_TRAFFIC of requests; the overflow is
    # answered without a thinking budget (output shrinks by REASONING_OUTPUT_MULT).
    cap_n = int(len(rows) * REASONING_CAP_TRAFFIC)
    overflow = max(0, len(think) - cap_n)
    keep_frac = (len(think) - overflow) / len(think) if think else 0.0
    a_cost = think_cost * keep_frac + (think_cost * (1 - keep_frac)) / REASONING_OUTPUT_MULT
    a_wh = e_think["wh"] * keep_frac + (
        e_think["wh"] * (1 - keep_frac)
        / (sustainability.REASONING_ENERGY_MULTIPLIER * REASONING_OUTPUT_MULT))
    # Policy B — keep every reasoning request, trim the thinking budget 6x -> 2x.
    trim = REASONING_TRIMMED_MULT / REASONING_OUTPUT_MULT
    b_cost = think_cost * trim
    b_wh = e_think["wh"] * trim

    per_req_ratio = ((e_think["wh"] / len(think)) / (e_plain["wh"] / len(plain))
                     if think and plain else 0.0)

    if verbose:
        print("== M2 Inference Cost Levers ==")
        print(f"requests={len(rows)}  tokens={total_tokens:,}")
        print(f"baseline  : ${base_cost:,.2f}/day   ${base_pm:.3f}/1M-token")
        print(f"optimized : ${opt_cost:,.2f}/day   ${opt_pm:.3f}/1M-token")
        print(f"savings   : {savings_pct:.1f}%  (cascade + caching + batch)")
        print(f"discount stack (batch + 100% cache): "
              f"{pricing.discount_stack(batch=True, cache_hit_frac=1.0):.3f} of naive")

        print("\n-- marginal contribution of each lever ($/day, applied in order) --")
        for name, amt in levers.items():
            print(f"  {name:32} ${amt:8.2f}   {amt / base_cost * 100:5.1f}% of baseline")

        be = pricing.cache_break_even_reads(write_cost_mult=CACHE_WRITE_MULT)
        print(f"\n-- EXTENSION 3: is the cache actually worth it? --")
        print(f"break-even re-reads @ {CACHE_WRITE_MULT}x write premium, 90% read discount: "
              f"{be:.2f} reads per prefix per {CACHE_TTL_MIN}-min TTL")
        for mult, label in ((1.0, "no write premium"), (1.25, "Anthropic 5-min TTL"),
                            (2.0, "Anthropic 1-hour TTL")):
            print(f"    write premium {mult:4.2f}x -> break-even "
                  f"{pricing.cache_break_even_reads(write_cost_mult=mult):5.2f} reads")
        print(f"{'cache group':28}{'hits':>7}{'writes':>8}{'avg reads':>11}{'worth it?':>11}")
        for key, st in sorted(cache_stats.items(), key=lambda x: -x[1]["avg_cache_reads"]):
            print(f"{key[0] + '/' + key[1]:28}{st['hits']:>7}{st['writes']:>8}"
                  f"{st['avg_cache_reads']:>11}{str(st['worth_it']):>11}")
        gated_off = [k for k, v in cache_stats.items() if not v["worth_it"]]
        print(f"gate closed for {len(gated_off)} group(s); "
              f"{cache_skipped_tokens:,} cached tokens billed at full price as a result")
        print(f"  an ungated 'cache everything' policy would claim "
              f"{ungated_savings_pct:.1f}% vs the honest {savings_pct:.1f}% "
              f"(${opt_cost - ungated_cost:.2f}/day of savings it has not actually earned)")
        print("  the metric is re-reads *inside the TTL*, not the raw hit rate: a prefix")
        print("  read 500x/day but once per 5-min window never banks the discount.")

        print(f"\n-- EXTENSION 4: reasoning budget --")
        print(f"{'segment':12}{'requests':>10}{'%traffic':>10}{'tokens':>12}"
              f"{'$/day':>10}{'%cost':>8}{'Wh/day':>12}{'%energy':>9}")
        for label, subset, cost, en in (("reasoning", think, think_cost, e_think),
                                        ("plain", plain, plain_cost, e_plain)):
            print(f"{label:12}{len(subset):>10}{len(subset) / len(rows) * 100:>9.1f}%"
                  f"{sum(int(num(r['input_tokens'])) + int(num(r['output_tokens'])) for r in subset):>12,}"
                  f"{cost:>10.2f}{cost / opt_cost * 100:>7.1f}%{en['wh']:>12,.0f}"
                  f"{en['wh'] / e_total_wh * 100:>8.1f}%")
        print(f"energy per reasoning request is {per_req_ratio:,.0f}x a plain one: "
              f"{sustainability.REASONING_ENERGY_MULTIPLIER:.0f}x from the deck's per-query")
        print(f"  multiplier, times ~{REASONING_OUTPUT_MULT}x more output tokens. Chain-of-thought")
        print("  is decoded token-by-token and decode is memory-bound: every extra thinking")
        print("  token re-reads the whole weight set from HBM, so the energy is real work.")
        print(f"  carbon: {e_think['gco2e']:,.0f} gCO2e/day from reasoning alone "
              f"(us-east-1), ${e_think['energy_usd']:.2f}/day of electricity")
        print(f"\n  routing rule A: cap reasoning at {REASONING_CAP_TRAFFIC:.0%} of requests "
              f"({cap_n} of {len(rows)}), answer the other {overflow} without a thinking budget")
        print(f"    -> ${think_cost - a_cost:,.2f}/day saved ({(think_cost - a_cost) * 30:,.0f}/month), "
              f"{e_think['wh'] - a_wh:,.0f} Wh/day saved")
        print(f"  routing rule B: keep all reasoning, trim the thinking budget "
              f"{REASONING_OUTPUT_MULT}x -> {REASONING_TRIMMED_MULT}x")
        print(f"    -> ${think_cost - b_cost:,.2f}/day saved ({(think_cost - b_cost) * 30:,.0f}/month), "
              f"{e_think['wh'] - b_wh:,.0f} Wh/day saved")

    return {
        "baseline_daily": round(base_cost, 2), "optimized_daily": round(opt_cost, 2),
        "baseline_per_m": round(base_pm, 3), "optimized_per_m": round(opt_pm, 3),
        "savings_pct": round(savings_pct, 1), "total_tokens": total_tokens,
        "ungated_savings_pct": round(ungated_savings_pct, 1),
        "ungated_daily": round(ungated_cost, 2),
        "levers_daily": {k: round(v, 2) for k, v in levers.items()},
        "cache_stats": cache_stats,
        "cache_break_even_reads": round(pricing.cache_break_even_reads(
            write_cost_mult=CACHE_WRITE_MULT), 3),
        "cache_gate_closed": [f"{k[0]}/{k[1]}" for k, v in cache_stats.items() if not v["worth_it"]],
        "reasoning": {
            "requests": len(think), "traffic_pct": round(len(think) / len(rows) * 100, 1),
            "tokens": think_tok,
            "cost_daily": round(think_cost, 2), "cost_pct": round(think_cost / opt_cost * 100, 1),
            "wh_daily": round(e_think["wh"], 1),
            "energy_pct": round(e_think["wh"] / e_total_wh * 100, 1),
            "gco2e_daily": round(e_think["gco2e"], 1),
            "energy_usd_daily": round(e_think["energy_usd"], 2),
            "per_request_energy_ratio": round(per_req_ratio, 1) if think and plain else 0,
            "cap_traffic_pct": REASONING_CAP_TRAFFIC * 100,
            "policy_a_savings_daily": round(think_cost - a_cost, 2),
            "policy_a_wh_saved": round(e_think["wh"] - a_wh, 1),
            "policy_b_savings_daily": round(think_cost - b_cost, 2),
            "policy_b_wh_saved": round(e_think["wh"] - b_wh, 1),
        },
        "energy_total_wh_daily": round(e_total_wh, 1),
    }


if __name__ == "__main__":
    run()
