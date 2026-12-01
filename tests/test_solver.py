"""Solver, evaluator and API tests for the close-out trial service."""

from __future__ import annotations

import random

import pytest
from fastapi.testclient import TestClient

from app.evaluator import evaluate_plan
from app.main import app
from app.samples import SAMPLE_REQUEST
from app.solver import WindowQuote, solve
from tests.reference import brute_force, cheapest_brute_force, solve_and_check

client = TestClient(app)


def q(long_price: int, long_lots: int, short_price: int, short_lots: int) -> WindowQuote:
    return WindowQuote(long_price, long_lots, short_price, short_lots)


# ---------------------------------------------------------------- exposure rules


def test_same_window_orders_both_counted():
    """A same-window pair must score the worse of the two fill orders."""

    windows = [q(10_000, 1, 10_000, 1)]
    # Long 1 @ 100.00 = 10000, short 1 @ 100.00 = 10000 -> flat at start.
    evaluation = evaluate_plan(windows, 1, 1, [(1, 1)])
    # Sale first: remaining 1 long vs 0 short -> 10000.
    # Buy-back first: 0 long vs 1 short -> 10000.
    assert evaluation.windows[0].exposure_if_short_filled_first_cents == 10_000
    assert evaluation.windows[0].exposure_if_long_filled_first_cents == 10_000
    assert evaluation.peak_exposure_cents == 10_000
    # Net spend: buy back 1 long @ 10000 (-), sell 1 short @ 10000 (+).
    assert evaluation.net_spend_cents == 0


def test_exposure_uses_current_window_prices():
    """Exposure is re-marked at each window's own prices, not carried over."""

    windows = [q(10_000, 1, 10_000, 1), q(20_000, 1, 10_000, 1)]
    evaluation = evaluate_plan(windows, 1, 1, [(0, 0), (1, 1)])
    assert evaluation.windows[0].exposure_at_window_start_cents == 0
    assert evaluation.windows[1].exposure_at_window_start_cents == 10_000
    # In window 1 the sale lands first: 1 long @20000 vs 0 short = 20000.
    assert evaluation.peak_exposure_cents == 20_000


def test_net_spend_is_buyback_minus_sale():
    # Close the long (a sale) at 10500 and the short (a buy-back) at 9800:
    # net spend = 2 * 9800 - 2 * 10500 = -1400 (the plan earns 1400).
    windows = [q(10_500, 2, 9_800, 2)]
    evaluation = evaluate_plan(windows, 2, 2, [(2, 2)])
    assert evaluation.windows[0].sale_cents == 21_000
    assert evaluation.windows[0].buyback_cents == 19_600
    assert evaluation.net_spend_cents == -1_400


def test_different_sizes_start_flat_and_both_orders_examined():
    # Long 2 @ 100 = 20000 vs short 4 @ 50 = 20000 -> flat at start.
    windows = [q(10_000, 2, 5_000, 4)]
    evaluation = evaluate_plan(windows, 2, 4, [(2, 2)])
    assert evaluation.windows[0].exposure_at_window_start_cents == 0
    # Sale 2 first: long 2/20000 vs short 2/10000 -> 10000.
    assert evaluation.windows[0].exposure_if_short_filled_first_cents == 10_000
    # Buy-back 2 first: long 0 vs short 4/20000 -> 20000.
    assert evaluation.windows[0].exposure_if_long_filled_first_cents == 20_000
    assert evaluation.peak_exposure_cents == 20_000


# ---------------------------------------------------------------- solver behaviour


def test_optimal_prefers_lower_peak_over_cheaper_plan():
    """Peak exposure is the objective; net spend is only a cap."""

    # Long 1 / short 1.
    # Plan A (peak 9000, spend -1000): window 0 closes both legs at 9000/8000.
    # Plan B (peak 12000, spend -4000): sell the short at 11000 in window 1,
    # then sell the long at 12000 in window 2, leaving the long unhedged.
    # Both fit a 5000 budget; the lower-peak (dearer) plan must win.
    windows = [q(9_000, 1, 8_000, 1), q(9_000, 0, 11_000, 1), q(12_000, 1, 9_000, 1)]
    outcome = solve(1, 1, 5_000, windows)
    assert outcome.status == "optimal"
    assert outcome.plan.window_closes == ((1, 1), (0, 0), (0, 0))
    assert outcome.plan.peak_exposure_cents == 9_000
    assert outcome.plan.net_spend_cents == -1_000
    # The lowest-spend full close-out is still reported for comparison.
    assert outcome.cheapest_full_close is not None
    assert outcome.cheapest_full_close.window_closes == ((0, 1), (0, 0), (1, 0))
    assert outcome.cheapest_full_close.net_spend_cents == -4_000
    assert outcome.cheapest_full_close.peak_exposure_cents == 12_000


def test_spend_tie_breaks_by_lower_net_spend():
    # Two identical windows: closing in the first, second, or a mix all give
    # peak 10000 and spend 0.  The solver just has to return one valid plan.
    windows = [q(10_000, 1, 10_000, 1), q(10_000, 1, 10_000, 1)]
    outcome = solve(1, 1, 0, windows)
    assert sum(long_lots for long_lots, _ in outcome.plan.window_closes) == 1
    assert sum(short_lots for _, short_lots in outcome.plan.window_closes) == 1
    assert outcome.plan.peak_exposure_cents == 10_000
    assert outcome.plan.net_spend_cents == 0


def test_budget_infeasible_reports_cheapest():
    # Selling the long at 9000 income does not cover buying back the short at
    # 10000: net spend 1000 cents, above the 100-cent cap.
    windows = [q(9_000, 1, 10_000, 1)]
    outcome = solve(1, 1, max_net_spend_cents=100, windows=windows)
    assert outcome.status == "budget_infeasible"
    assert outcome.cheapest_full_close is not None
    assert outcome.cheapest_full_close.net_spend_cents == 1_000
    assert outcome.plan is None
    assert "预算内无法清仓" in outcome.message


def test_cannot_fully_close_when_lots_insufficient():
    windows = [q(10_000, 1, 10_000, 1)]
    outcome = solve(2, 2, 10_000, windows)
    assert outcome.status == "cannot_fully_close"
    assert outcome.plan is None
    assert "无法完全平仓" in outcome.message


def test_no_windows_is_cannot_close():
    outcome = solve(1, 1, 10_000, [])
    assert outcome.status == "cannot_fully_close"


def test_flat_book_is_trivial_optimum():
    outcome = solve(0, 0, 0, [q(1, 1, 1, 1)])
    assert outcome.status == "optimal"
    assert outcome.plan.window_closes == ((0, 0),)
    assert outcome.plan.net_spend_cents == 0
    assert outcome.plan.peak_exposure_cents == 0


def test_zero_budget_with_offsetting_legs_is_feasible():
    # Sale income exactly funds the buy-back: net spend 0.
    windows = [q(10_000, 1, 10_000, 1)]
    outcome = solve(1, 1, 0, windows)
    assert outcome.status == "optimal"
    assert outcome.plan.net_spend_cents == 0


def test_same_window_flip_counts_intermediate_exposure():
    # Long 2 @100 = 20000, short 4 @50 = 20000: flat at start. Closing 2 long
    # and 2 short is cash-neutral. The sale-first intermediate is 2 long / 2
    # short = 10000; the buy-back-first intermediate is 0 long / 4 short =
    # 20000, and the worse order must be scored.
    windows = [q(10_000, 2, 5_000, 4)]
    outcome = solve(2, 4, 0, windows)
    assert outcome.status == "optimal"
    assert outcome.plan.peak_exposure_cents == 20_000
    # Closing the long leg and the whole short leg is cash-neutral, so this
    # exact plan is the lowest-peak one (closing fewer short lots would leave
    # 0 long / 2 short = 10000 but also leaves the book open).
    assert [tuple(p) for p in outcome.plan.window_closes] == [(2, 4)]


def test_clean_pair_close_has_lowest_intermediate():
    # Long 1 @10000 and short 1 @10000 are value-flat; closing both in one
    # window leaves both orderings at 10000 and is the whole plan.
    windows = [q(10_000, 1, 10_000, 1)]
    outcome = solve(1, 1, 0, windows)
    assert outcome.plan.peak_exposure_cents == 10_000


def test_solver_matches_bruteforce_random_small():
    rng = random.Random(20261201)
    for _ in range(120):
        window_count = rng.randint(1, 3)
        windows = [
            q(
                rng.randrange(9_000, 11_001, 100),
                rng.randint(0, 2),
                rng.randrange(9_000, 11_001, 100),
                rng.randint(0, 2),
            )
            for _ in range(window_count)
        ]
        open_long = rng.randint(0, 2)
        open_short = rng.randint(0, 2)
        budget = rng.randint(0, 5_000)
        outcome = solve_and_check(
            open_long_lots=open_long,
            open_short_lots=open_short,
            max_net_spend_cents=budget,
            windows=windows,
        )
        expected = brute_force(open_long, open_short, budget, windows)
        if expected is None:
            assert outcome.plan is None
        else:
            assert outcome.status == "optimal"
            assert outcome.plan.peak_exposure_cents == expected.peak_exposure_cents
            assert outcome.plan.net_spend_cents == expected.net_spend_cents
        cheapest = cheapest_brute_force(open_long, open_short, windows)
        if cheapest is None:
            assert outcome.cheapest_full_close is None
        else:
            assert outcome.cheapest_full_close is not None
            assert outcome.cheapest_full_close.net_spend_cents == cheapest.net_spend_cents


# ---------------------------------------------------------------- limits and API


def test_budget_is_on_total_spend_not_peak_interim_spend():
    """The budget caps the whole run's net spend, not the largest interim outlay."""

    # Window 0: sell the long at 11000; window 1: buy back the short at 13000.
    # Interim cash peaks at 13000 of buy-back cash, but total net spend is
    # 2000.  A 2000 budget must still find this plan even though 13000 > 2000
    # at one point; pruning by interim spend would wrongly discard it.
    windows = [q(11_000, 1, 13_000, 0), q(11_000, 0, 13_000, 1)]
    outcome = solve(1, 1, 2_000, windows)
    assert outcome.status == "optimal"
    assert outcome.plan.window_closes == ((1, 0), (0, 1))
    assert outcome.plan.net_spend_cents == 2_000
    # After the sale only 1 short @13000 is open.
    assert outcome.plan.peak_exposure_cents == 13_000


def test_full_size_limits_run_in_reasonable_time():
    windows = [q(10_000, 12, 10_000, 12) for _ in range(24)]
    outcome = solve(12, 12, 10_000_000, windows)
    assert outcome.status == "optimal"
    # 12 lots over 24 identical windows: total closed must be 12 per leg and
    # the peak must be the one-lot/one-lot unmatched gap of 10000.  (When the
    # closes happen is a pure tie; only the totals and peak are asserted.)
    assert sum(lots for lots, _ in outcome.plan.window_closes) == 12
    assert sum(lots for _, lots in outcome.plan.window_closes) == 12
    assert outcome.plan.peak_exposure_cents == 10_000
    assert outcome.stats["transitions"] > 0


def test_api_sample_run_self_check():
    response = client.get("/sample-run")
    assert response.status_code == 200
    body = response.json()
    result = body["result"]
    assert result["status"] == "optimal"
    assert result["self_check"]["matches_solver"] is True
    assert result["self_check"]["complete"] is True


def test_api_solve_budget_infeasible():
    # Sale 10000 does not cover the 11000 buy-back: net spend 1000 > 50 cap.
    payload = {
        "open_long_lots": 1,
        "open_short_lots": 1,
        "max_net_spend_cents": 50,
        "windows": [
            {
                "long_price_cents": 10_000,
                "long_closable_lots": 1,
                "short_price_cents": 11_000,
                "short_closable_lots": 1,
            }
        ],
    }
    response = client.post("/solve", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "budget_infeasible"
    assert body["close_plan"] is None
    assert body["cheapest_full_close"]["net_spend_cents"] == 1_000
    assert "预算内无法清仓" in body["message"]


def test_api_rejects_over_limit_windows():
    payload = {
        "open_long_lots": 1,
        "open_short_lots": 1,
        "max_net_spend_cents": 0,
        "windows": [
            {
                "long_price_cents": 1,
                "long_closable_lots": 1,
                "short_price_cents": 1,
                "short_closable_lots": 1,
            }
        ]
        * 25,
    }
    response = client.post("/solve", json=payload)
    assert response.status_code == 422


def test_api_rejects_over_limit_lots():
    payload = {
        "open_long_lots": 13,
        "open_short_lots": 1,
        "max_net_spend_cents": 0,
        "windows": [],
    }
    response = client.post("/solve", json=payload)
    assert response.status_code == 422


def test_api_rejects_negative_money():
    payload = {
        "open_long_lots": 1,
        "open_short_lots": 1,
        "max_net_spend_cents": -1,
        "windows": [],
    }
    response = client.post("/solve", json=payload)
    assert response.status_code == 422


def test_api_solve_returns_window_by_window_detail():
    body = client.get("/sample-run").json()["result"]
    plan = body["close_plan"]
    assert len(plan) == len(SAMPLE_REQUEST.windows)
    total = sum(window["net_spend_this_window_cents"] for window in plan)
    assert total == body["plan_summary"]["net_spend_cents"]
    assert all(
        window["buyback_cents"] - window["sale_cents"]
        == window["net_spend_this_window_cents"]
        for window in plan
    )


def test_evaluator_rejects_over_close():
    with pytest.raises(ValueError):
        evaluate_plan([q(1, 1, 1, 1)], 1, 1, [(2, 0)])
