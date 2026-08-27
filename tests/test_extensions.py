"""Tests for the YOUR-TURN extensions.

Separate file on purpose: the five instructor test files are left untouched. The
first test here is a regression guard proving that is true in behaviour too — the
documented `recommend_tier` contract still holds after the extension.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from finops import pricing
from missions import m1_efficiency_audit, m2_inference_levers, m3_purchasing, m6_carbon_scheduling


# --------------------------------------------------------------- regression guard
def test_recommend_tier_default_contract_unchanged():
    """The documented policy must survive the extension untouched."""
    assert pricing.recommend_tier(2, True) == "spot"
    assert pricing.recommend_tier(24, False) == "reserved"
    assert pricing.recommend_tier(4, False) == "on_demand"


def test_recommend_tier_new_factors_are_opt_in():
    # a type reclaimed harder than the tolerance is no longer sent to spot on faith
    assert pricing.recommend_tier(2, True, gpu_type="L4", max_interrupt_rate=0.10) != "spot"
    assert pricing.recommend_tier(2, True, gpu_type="H100", max_interrupt_rate=0.10) == "spot"
    # a high-duty job that only lives a few days should not strand a commitment
    assert pricing.recommend_tier(24, False, job_days=3) == "on_demand"
    assert pricing.recommend_tier(24, False, job_days=365) == "reserved"


# ------------------------------------------------------- extension 1: purchasing
def test_interrupt_rate_lookup():
    assert pricing.interrupt_rate_for("H100") < pricing.interrupt_rate_for("L4")
    assert pricing.interrupt_rate_for(None) == pricing.DEFAULT_INTERRUPT_RATE
    assert pricing.interrupt_rate_for("not-a-gpu") == pricing.DEFAULT_INTERRUPT_RATE


def test_spot_break_even_interrupt_rate_matches_the_simulation():
    """At the break-even rate, spot and on-demand must cost the same."""
    be = pricing.spot_break_even_interrupt_rate(1.50, 2.50)
    sim = pricing.spot_checkpoint_cost(100, 1.50, 2.50, interrupt_rate=be)
    assert abs(sim["spot_cost"] - sim["on_demand_cost"]) < 1e-6
    # just past it, spot loses
    worse = pricing.spot_checkpoint_cost(100, 1.50, 2.50, interrupt_rate=be * 1.1)
    assert worse["spot_cost"] > worse["on_demand_cost"]


def test_effective_discount_is_per_type_not_flat():
    a10g = pricing.effective_discount(1.00, 0.60)   # 40%
    a100 = pricing.effective_discount(1.79, 1.00)   # 44.1%
    assert abs(a10g - 0.40) < 1e-9
    assert a100 > a10g                              # the flat-45% assumption fits neither
    assert pricing.effective_discount(0.0, 1.0) == 0.0


def test_reserved_is_billed_around_the_clock():
    """A commitment costs the same whether or not you use it — that is the point."""
    assert pricing.reserved_monthly_cost(1.40, num_gpus=1, days=30) == 1.40 * 24 * 30
    assert pricing.reserved_monthly_cost(1.40, num_gpus=4, days=30) == 1.40 * 24 * 30 * 4


def test_recommend_tier_v2_picks_the_cheapest_priced_option():
    d = pricing.recommend_tier_v2(
        hours_per_day=20, interruptible=True, on_demand_hr=2.50, spot_hr=1.50,
        reserved_1yr_hr=2.00, reserved_3yr_hr=1.40, num_gpus=8, days=30, gpu_type="H100")
    assert d["monthly_cost"] == min(d["options"].values())
    assert d["tier"] in ("spot", "reserved", "on_demand")
    # a deep spot discount beats a reservation even at 83% duty
    assert d["tier"] == "spot"


def test_recommend_tier_v2_will_not_commit_for_a_short_job():
    d = pricing.recommend_tier_v2(
        hours_per_day=24, interruptible=False, on_demand_hr=1.00, spot_hr=0.40,
        reserved_1yr_hr=0.80, reserved_3yr_hr=0.60, days=3)
    assert "reserved_3yr" not in d["options"] and "reserved_1yr" not in d["options"]
    assert d["tier"] == "on_demand"


# ------------------------------------------------------------ extension 3: cache
def test_cache_break_even_reads():
    # no write premium and no storage -> caching pays from the very first read
    assert pricing.cache_break_even_reads(write_cost_mult=1.0) == 0.0
    # 25% write premium against a 90%-off read: 0.25 / 0.9
    assert abs(pricing.cache_break_even_reads(1.25, 0.10) - 0.25 / 0.9) < 1e-9
    # a pricier write raises the bar
    assert pricing.cache_break_even_reads(2.0, 0.10) > pricing.cache_break_even_reads(1.25, 0.10)
    # so does paying to store the entry
    assert (pricing.cache_break_even_reads(1.25, 0.10, storage_cost_ratio=1.0)
            > pricing.cache_break_even_reads(1.25, 0.10))


def test_cache_is_worth_it_follows_the_break_even():
    be = pricing.cache_break_even_reads(1.25, 0.10)
    assert pricing.cache_is_worth_it(be + 0.01) is True
    assert pricing.cache_is_worth_it(be - 0.01) is False
    assert pricing.cache_is_worth_it(0.0) is False
    # a prefix read twice is worth caching until storage costs get silly
    assert pricing.cache_is_worth_it(2.0) is True
    assert pricing.cache_is_worth_it(2.0, storage_cost_ratio=5.0) is False


def test_m2_cache_gate_is_applied_and_never_flatters_the_result():
    r2 = m2_inference_levers.run(verbose=False)
    # the honest number can only be <= what an ungated policy would claim
    assert r2["savings_pct"] <= r2["ungated_savings_pct"]
    assert r2["optimized_daily"] >= r2["ungated_daily"]
    # low-volume untagged groups must not clear the break-even
    assert any("(untagged)" in g for g in r2["cache_gate_closed"])


# -------------------------------------------------------- extension 2: rightsize
def test_rightsize_never_proposes_a_box_that_cannot_run_the_work():
    r1 = m1_efficiency_audit.run(verbose=False)
    cat = {c["gpu_type"]: c for c in r1["catalog_efficiency"]}
    assert r1["rightsize"], "expected right-sizing proposals"
    for p in r1["rightsize"]:
        box = cat[p["proposed"]]
        assert box["hbm_gb"] >= p["need_vram_gb"]
        assert box["peak_bw_tbs"] >= p["need_bw_tbs"]
        assert box["peak_tflops_fp16"] >= p["need_tflops"]
        assert p["monthly_savings"] >= 0


def test_cheapest_gpu_per_hour_is_not_the_cheapest_per_bandwidth():
    """The whole reason to shop on $/TB-s: the orderings disagree."""
    r1 = m1_efficiency_audit.run(verbose=False)
    rows = r1["catalog_efficiency"]
    cheapest_hr = min(rows, key=lambda r: r["on_demand_hr"])["gpu_type"]
    cheapest_bw = min(rows, key=lambda r: r["usd_per_tbs"])["gpu_type"]
    assert cheapest_hr != cheapest_bw


# ----------------------------------------------------- extension 5: carbon-aware
def test_carbon_scheduling_moves_only_interruptible_work():
    r6 = m6_carbon_scheduling.run(verbose=False)
    assert 0 < r6["movable_kwh"] < r6["total_kwh"]
    assert r6["cleanest_region"] == "europe-north1"
    assert r6["kg_co2e_saved"] > 0 and r6["carbon_saved_pct"] > 0
    assert len(r6["regions"]) == 5
    # cleanest and cheapest are different regions — the trade-off the report calls out
    assert r6["cleanest_region"] != r6["cheapest_region"]


# ------------------------------------------- the policy comparison stays coherent
def test_m3_reports_both_policies_and_still_recommends_both_tiers():
    r3 = m3_purchasing.run(verbose=False)
    tiers = {r["tier"] for r in r3["recommendations"]}
    assert {"spot", "reserved"} <= tiers
    assert r3["savings_pct"] > 0 and r3["baseline_policy_savings_pct"] > 0
    # v1 flatters itself: pricing reservations at hours used understates their cost
    assert r3["optimized_monthly"] >= r3["baseline_policy_monthly"]
    for r in r3["recommendations"]:
        assert r["optimized"] == min(round(v) for v in r["options"].values())
