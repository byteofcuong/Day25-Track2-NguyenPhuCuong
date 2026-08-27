"""Pricing & purchasing economics — measure in $/1M-token, not $/GPU-hr.

Figures are June-2026 as-of snapshots from the deck's RESEARCH dossier; treat
live prices as fast-moving (re-baseline before each cohort).
"""
from __future__ import annotations


def request_cost(
    input_tok: int,
    output_tok: int,
    price_in_per_m: float,
    price_out_per_m: float,
    cached_in: int = 0,
    cache_discount: float = 0.10,   # Anthropic cached-read ~0.1x (=-90%)
    batch: bool = False,
    batch_discount: float = 0.50,   # Batch API ~ -50%
) -> float:
    """USD cost of a single request. Cached input billed at cache_discount x price."""
    cached_in = min(max(0, cached_in), input_tok)
    uncached_in = input_tok - cached_in
    cost = (
        (uncached_in / 1e6) * price_in_per_m
        + (cached_in / 1e6) * price_in_per_m * cache_discount
        + (output_tok / 1e6) * price_out_per_m
    )
    if batch:
        cost *= batch_discount
    return cost


def dollars_per_million(total_cost_usd: float, total_tokens: int) -> float:
    """Aggregate unit economics: $ per 1,000,000 tokens served."""
    if total_tokens <= 0:
        return 0.0
    return total_cost_usd / (total_tokens / 1e6)


def discount_stack(
    batch: bool = False,
    cache_hit_frac: float = 0.0,
    batch_discount: float = 0.50,
    cache_discount: float = 0.10,
) -> float:
    """Effective fraction of the naive bill after stacking discounts (input-heavy view).

    Discounts MULTIPLY: cache applies to the cached share of input, batch to the
    whole bill. batch + 100% cache-hit -> 0.5 * 0.1 = 0.05 (~95% off).
    """
    cache_mult = cache_hit_frac * cache_discount + (1.0 - cache_hit_frac)
    batch_mult = batch_discount if batch else 1.0
    return cache_mult * batch_mult


def break_even_utilization(discount_frac: float) -> float:
    """Utilization at which a commitment pays off ~= 1 - discount.

    A 45% reserved discount needs ~55% utilization (~13.2h/day) to beat on-demand.
    """
    return max(0.0, min(1.0, 1.0 - discount_frac))


def recommend_tier(
    hours_per_day: float,
    interruptible: bool,
    reserved_discount: float = 0.45,
    gpu_type: str | None = None,
    job_days: float | None = None,
    max_interrupt_rate: float = 0.20,
    min_days_to_commit: float = 14.0,
) -> str:
    """Pick a purchasing tier from a workload's duty cycle + interruptibility.

    DOCUMENTED simple policy (kept verbatim as the default behaviour):
      - interruptible & not 24/7  -> 'spot'      (checkpoint and ride the discount)
      - duty cycle >= break-even  -> 'reserved'  (steady, high utilization)
      - otherwise                 -> 'on_demand' (spiky / low duty)

    YOUR-TURN EXTENSION 1 bolts two missing factors onto that policy. Both arrive
    as keyword args whose defaults reproduce the original decisions exactly, so
    the documented contract above still holds:

      * `gpu_type`  -> the spot gate consults that type's real reclaim rate
        (`SPOT_INTERRUPT_RATE`). A type reclaimed more often than
        `max_interrupt_rate` is no longer sent to spot on faith.
      * `job_days`  -> you do not sign a multi-year commitment for a job that
        lives days. Under `min_days_to_commit` a high-duty job stays on-demand
        rather than stranding a reservation.

    This is still a *rule*. `recommend_tier_v2()` is the price-aware version:
    it stops guessing and prices all four options against the real catalog.
    """
    duty = max(0.0, hours_per_day) / 24.0
    be = break_even_utilization(reserved_discount)
    if interruptible and hours_per_day < 24 and interrupt_rate_for(gpu_type) <= max_interrupt_rate:
        return "spot"
    if duty >= be:
        if job_days is not None and job_days < min_days_to_commit:
            return "on_demand"  # too short-lived to strand a commitment on
        return "reserved"
    return "on_demand"


def spot_checkpoint_cost(
    job_hours: float,
    spot_hr: float,
    on_demand_hr: float,
    interrupt_rate: float = 0.05,      # per-hour chance (H100 spot ~<5%)
    ckpt_overhead_frac: float = 0.03,  # steady cost of writing checkpoints
    rework_hours_per_interrupt: float = 0.5,
) -> dict:
    """Effective cost of running a checkpointable job on spot vs on-demand.

    Interruptions waste the compute since the last checkpoint (rework); checkpointing
    adds a small steady overhead. Spot still wins for interruptible jobs.
    """
    expected_interrupts = job_hours * interrupt_rate
    rework_hours = expected_interrupts * rework_hours_per_interrupt
    effective_hours = job_hours * (1.0 + ckpt_overhead_frac) + rework_hours
    spot_cost = effective_hours * spot_hr
    on_demand_cost = job_hours * on_demand_hr
    savings_pct = (1.0 - spot_cost / on_demand_cost) * 100.0 if on_demand_cost > 0 else 0.0
    return {
        "spot_effective_hours": round(effective_hours, 2),
        "spot_cost": round(spot_cost, 2),
        "on_demand_cost": round(on_demand_cost, 2),
        "savings_pct": round(savings_pct, 1),
    }


# ---------------------------------------------------------------------------
# YOUR-TURN EXTENSION 1 — purchasing policy that prices options instead of
# guessing at them (see missions/m3_purchasing.py for the measured before/after)
# ---------------------------------------------------------------------------

# Per-hour probability a spot instance of this type is reclaimed. Scarce, in-demand
# accelerators are actually *safer* on spot than commodity ones: everybody wants an
# H100 on-demand, so the neocloud keeps deep spot pools; nobody bids for A10G/L4
# capacity, so those pools are thin and get preempted hard. June-2026 illustrative.
SPOT_INTERRUPT_RATE = {
    "B200": 0.02,
    "H100": 0.03,
    "H200": 0.03,
    "A100": 0.05,
    "MI300X": 0.06,
    "A10G": 0.12,
    "L4": 0.15,
}
DEFAULT_INTERRUPT_RATE = 0.08  # unknown type -> assume mid-pack, still spot-eligible


def interrupt_rate_for(gpu_type: str | None = None) -> float:
    """Per-hour spot reclaim probability for a GPU type (falls back to the mid-pack)."""
    return SPOT_INTERRUPT_RATE.get(gpu_type or "", DEFAULT_INTERRUPT_RATE)


def spot_break_even_interrupt_rate(
    spot_hr: float,
    on_demand_hr: float,
    ckpt_overhead_frac: float = 0.03,
    rework_hours_per_interrupt: float = 0.5,
) -> float:
    """Reclaim rate at which spot stops beating on-demand — the number to argue about.

    Inverts `spot_checkpoint_cost`: spot loses once
        (1 + ckpt_overhead + rate * rework) * spot_hr  >  on_demand_hr
    A deep spot discount buys a lot of tolerance for interruptions, which is why
    "spot is too risky" is an assertion, not an analysis.
    """
    if spot_hr <= 0 or on_demand_hr <= 0 or rework_hours_per_interrupt <= 0:
        return 0.0
    rate = (on_demand_hr / spot_hr - (1.0 + ckpt_overhead_frac)) / rework_hours_per_interrupt
    return max(0.0, rate)


def effective_discount(list_hr: float, commit_hr: float) -> float:
    """Real discount of a committed rate vs the on-demand rate (0..1).

    The simple policy assumes a flat 45% for every GPU. The catalog disagrees:
    A10G 3yr is only 40% off while A100 3yr is 44.1% — and since break-even
    utilization is 1 - discount, each type has its *own* break-even.
    """
    if list_hr <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - commit_hr / list_hr))


def reserved_monthly_cost(commit_hr: float, num_gpus: int = 1, days: int = 30) -> float:
    """A reservation bills the committed capacity 24/7 — used hours are irrelevant.

    This is the whole point of `break_even_utilization()`: costing a reservation at
    `hours_actually_used * reserved_hr` silently assumes you can hand the capacity
    back when idle, which makes reserved look free and inflates the savings.
    """
    return max(0.0, commit_hr) * 24.0 * max(0, days) * max(0, num_gpus)


def recommend_tier_v2(
    hours_per_day: float,
    interruptible: bool,
    on_demand_hr: float,
    spot_hr: float = 0.0,
    reserved_1yr_hr: float = 0.0,
    reserved_3yr_hr: float = 0.0,
    num_gpus: int = 1,
    days: int = 30,
    gpu_type: str | None = None,
    min_days_to_commit: float = 14.0,
    min_days_for_3yr: float = 30.0,
) -> dict:
    """Price on-demand / spot+checkpoint / reserved-1yr / reserved-3yr, return the cheapest.

    Improvements over `recommend_tier()`:
      1. per-type interruption rate feeds the real spot simulation, so 'spot' is an
         arithmetic result rather than a reflex triggered by `interruptible=1`;
      2. per-type effective discount instead of a flat 45% assumption;
      3. reservations are billed 24/7 (`reserved_monthly_cost`), so break-even
         utilization is actually enforced instead of merely documented;
      4. commitment term is gated on how long the workload is expected to live.

    Returns the decision plus every priced option, so a report can show its work.
    """
    used_hours = max(0.0, hours_per_day) * max(0, days) * max(0, num_gpus)
    duty = max(0.0, hours_per_day) / 24.0
    rate = interrupt_rate_for(gpu_type)

    options: dict[str, float] = {"on_demand": used_hours * on_demand_hr}
    if interruptible and spot_hr > 0:
        options["spot"] = spot_checkpoint_cost(
            used_hours, spot_hr, on_demand_hr, interrupt_rate=rate
        )["spot_cost"]
    if reserved_1yr_hr > 0 and days >= min_days_to_commit:
        options["reserved_1yr"] = reserved_monthly_cost(reserved_1yr_hr, num_gpus, days)
    if reserved_3yr_hr > 0 and days >= min_days_for_3yr:
        options["reserved_3yr"] = reserved_monthly_cost(reserved_3yr_hr, num_gpus, days)

    choice = min(options, key=lambda k: options[k])
    tier = "reserved" if choice.startswith("reserved") else choice
    term = {"reserved_1yr": "1yr", "reserved_3yr": "3yr"}.get(choice)

    if tier == "spot":
        be_rate = spot_break_even_interrupt_rate(spot_hr, on_demand_hr)
        reason = (f"interruptible, {rate:.0%}/h reclaim vs {be_rate:.0%}/h break-even "
                  f"-> checkpointed spot is cheapest")
    elif tier == "reserved":
        disc = effective_discount(on_demand_hr, reserved_3yr_hr if term == "3yr" else reserved_1yr_hr)
        reason = (f"duty {duty:.0%} >= break-even {break_even_utilization(disc):.0%} "
                  f"at this type's real {disc:.0%} {term} discount")
    else:
        reason = f"duty {duty:.0%} too low to commit and job is not interruptible"

    return {
        "tier": tier,
        "term": term,
        "choice": choice,
        "monthly_cost": round(options[choice], 2),
        "options": {k: round(v, 2) for k, v in options.items()},
        "duty": round(duty, 3),
        "interrupt_rate": rate,
        "spot_break_even_rate": round(spot_break_even_interrupt_rate(spot_hr, on_demand_hr), 3)
        if spot_hr > 0 else 0.0,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# YOUR-TURN EXTENSION 3 — prompt caching has a break-even too
# ---------------------------------------------------------------------------

def cache_break_even_reads(
    write_cost_mult: float = 1.25,
    read_discount: float = 0.10,
    storage_cost_ratio: float = 0.0,
) -> float:
    """Minimum re-reads of a cached prefix before prompt caching pays for itself.

    Writing a cache entry costs a *premium* (`write_cost_mult`, e.g. Anthropic's
    1.25x for a 5-minute TTL), and some providers also bill storage per hour
    (`storage_cost_ratio`, expressed as a multiple of one write). Each subsequent
    read then saves `1 - read_discount` of full input price. So:

        reads * (1 - read_discount)  >  (write_cost_mult - 1) + storage_cost_ratio

    Note the break-even is measured in *reads before the TTL expires* — a prefix
    read 100 times a day but only once per 5-minute window never banks the saving.
    """
    saving_per_read = 1.0 - read_discount
    if saving_per_read <= 0:
        return float("inf")
    extra = max(0.0, write_cost_mult - 1.0) + max(0.0, storage_cost_ratio)
    return extra / saving_per_read


def cache_is_worth_it(
    avg_cache_reads: float,
    write_cost_mult: float = 1.25,
    read_discount: float = 0.10,
    storage_cost_ratio: float = 0.0,
) -> bool:
    """True when a prefix is re-read often enough for caching to beat not caching."""
    return avg_cache_reads > cache_break_even_reads(
        write_cost_mult, read_discount, storage_cost_ratio
    )
