"""Independent brute force used only by the tests (tiny instances)."""

from __future__ import annotations

from itertools import product

from app.evaluator import evaluate_plan
from app.solver import Plan, WindowQuote, solve


def brute_force(
    open_long: int,
    open_short: int,
    budget: int,
    windows: list[WindowQuote],
) -> Plan | None:
    """Enumerate every legal close sequence and pick the true optimum."""

    choices = []
    for quote in windows:
        choices.append(
            [
                (long_closed, short_closed)
                for long_closed in range(min(quote.long_closable_lots, open_long) + 1)
                for short_closed in range(min(quote.short_closable_lots, open_short) + 1)
            ]
        )
    best: Plan | None = None
    for closes in product(*choices):
        try:
            evaluation = evaluate_plan(windows, open_long, open_short, closes)
        except ValueError:
            continue
        if not evaluation.complete or evaluation.net_spend_cents > budget:
            continue
        candidate = Plan(
            window_closes=tuple(closes),
            net_spend_cents=evaluation.net_spend_cents,
            peak_exposure_cents=evaluation.peak_exposure_cents,
        )
        if best is None or (
            candidate.peak_exposure_cents,
            candidate.net_spend_cents,
        ) < (best.peak_exposure_cents, best.net_spend_cents):
            best = candidate
    return best


def cheapest_brute_force(
    open_long: int,
    open_short: int,
    windows: list[WindowQuote],
) -> Plan | None:
    choices = []
    for quote in windows:
        choices.append(
            [
                (long_closed, short_closed)
                for long_closed in range(min(quote.long_closable_lots, open_long) + 1)
                for short_closed in range(min(quote.short_closable_lots, open_short) + 1)
            ]
        )
    best: Plan | None = None
    for closes in product(*choices):
        try:
            evaluation = evaluate_plan(windows, open_long, open_short, closes)
        except ValueError:
            continue
        if not evaluation.complete:
            continue
        candidate = Plan(
            window_closes=tuple(closes),
            net_spend_cents=evaluation.net_spend_cents,
            peak_exposure_cents=evaluation.peak_exposure_cents,
        )
        if best is None or (
            candidate.net_spend_cents,
            candidate.peak_exposure_cents,
        ) < (best.net_spend_cents, best.peak_exposure_cents):
            best = candidate
    return best


def solve_and_check(**kwargs):
    outcome = solve(**kwargs)
    if outcome.plan is not None:
        evaluation = evaluate_plan(
            kwargs["windows"],
            kwargs["open_long_lots"],
            kwargs["open_short_lots"],
            outcome.plan.window_closes,
        )
        assert evaluation.complete
        assert evaluation.net_spend_cents == outcome.plan.net_spend_cents
        assert evaluation.peak_exposure_cents == outcome.plan.peak_exposure_cents
    return outcome
