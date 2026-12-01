"""Exact dynamic-programming solver for the paired-trade close-out problem.

All money amounts are integer cents.  Exposure is the absolute difference
between the remaining long market value and the remaining short market value,
marked at the prices of the window in which it is measured.

Rules modelled here:

* Each window offers a per-lot long price and short price, plus a closable lot
  count per leg.  Closing a long lot is a **sale** (income); closing a short
  lot is a **buy-back** (spend).
* At most one fill per leg per window, for a whole number of lots.
* Exposure is measured at the start of every window (at that window's prices)
  and after every fill (also at that window's prices).
* When both legs fill in the same window, the two possible orderings -- sale
  first, then buy-back, and buy-back first, then sale -- both count toward the
  peak, including the intermediate half-closed position.  No extra cash
  availability constraint is imposed between the two fills.

The DP keeps, for every remaining position state ``(open_long, open_short)``, a
Pareto frontier of ``(net_spend, peak_exposure)`` histories.  A history with the
same remaining position that is no worse on both criteria dominates another
one: future cash flows and future exposure depend only on the remaining
position and on the remaining windows.  Since sales can arrive in later
windows, interim spend is not monotone and is never pruned against the budget;
only the final spend is compared with the cap.

The objective, among budget-feasible full close-outs, is the lowest peak
exposure; ties are broken by lower net spend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

MAX_OPEN_LOTS_PER_LEG = 12
MAX_WINDOWS = 24


@dataclass(frozen=True, slots=True)
class WindowQuote:
    """Per-lot prices and closable lots for one synthetic trading window."""

    long_price_cents: int
    long_closable_lots: int
    short_price_cents: int
    short_closable_lots: int


@dataclass(frozen=True, slots=True)
class Plan:
    """A complete close-out plan (window entries with no trade are ``(0, 0)``)."""

    window_closes: tuple[tuple[int, int], ...]
    net_spend_cents: int
    peak_exposure_cents: int


@dataclass(frozen=True, slots=True)
class SolveOutcome:
    """Result of a solve.

    ``status`` is one of:

    * ``optimal``             -- a full close-out within the budget was found
    * ``budget_infeasible``   -- a full close-out exists, but every one of them
                                 costs more than the budget
    * ``cannot_fully_close``  -- the windows / closable lots cannot close both
                                 legs
    """

    status: str
    message: str
    plan: Optional[Plan]
    cheapest_full_close: Optional[Plan]
    remaining_open_long_lots: int
    remaining_open_short_lots: int
    stats: dict


class _Node:
    """One Pareto-optimal partial history for a remaining-position state."""

    __slots__ = (
        "spend",
        "peak",
        "parent",
        "long_closed",
        "short_closed",
        "window_index",
    )

    def __init__(
        self,
        spend: int,
        peak: int,
        parent: Optional["_Node"],
        long_closed: int,
        short_closed: int,
        window_index: int,
    ) -> None:
        self.spend = spend
        self.peak = peak
        self.parent = parent
        self.long_closed = long_closed
        self.short_closed = short_closed
        self.window_index = window_index


def _exposure(open_long: int, open_short: int, quote: WindowQuote) -> int:
    """Absolute long-vs-short market value gap at the quote's prices."""

    return abs(open_long * quote.long_price_cents - open_short * quote.short_price_cents)


def _prune_frontier(nodes: list[_Node]) -> list[_Node]:
    """Keep only Pareto-optimal ``(spend, peak)`` nodes.

    Sorted by spend ascending and then peak ascending, a node survives only if
    its peak is strictly lower than every survivor so far.  The strict test
    also drops equal-spend / equal-peak duplicates while keeping the first
    generated node for a deterministic tie-break.
    """

    nodes.sort(key=lambda node: (node.spend, node.peak))
    kept: list[_Node] = []
    best_peak: Optional[int] = None
    for node in nodes:
        if best_peak is None or node.peak < best_peak:
            kept.append(node)
            best_peak = node.peak
    return kept


def _reconstruct(node: _Node, window_count: int) -> tuple[tuple[int, int], ...]:
    closes = [[0, 0] for _ in range(window_count)]
    cursor: Optional[_Node] = node
    while cursor is not None and cursor.parent is not None:
        closes[cursor.window_index][0] = cursor.long_closed
        closes[cursor.window_index][1] = cursor.short_closed
        cursor = cursor.parent
    return tuple((long_lots, short_lots) for long_lots, short_lots in closes)


def _expand_state(
    remaining_long: int,
    remaining_short: int,
    frontier: list[_Node],
    quote: WindowQuote,
    index: int,
) -> dict[tuple[int, int], list[_Node]]:
    """Generate every child state reachable in this window from one state."""

    children: dict[tuple[int, int], list[_Node]] = {}
    window_start = _exposure(remaining_long, remaining_short, quote)
    max_long = min(quote.long_closable_lots, remaining_long)
    max_short = min(quote.short_closable_lots, remaining_short)
    long_price = quote.long_price_cents
    short_price = quote.short_price_cents

    # The intermediate exposures depend only on the quote, the state and the
    # fill size, not on the history, so precompute them by fill size.
    after_both = [
        [
            abs(
                (remaining_long - long_closed) * long_price
                - (remaining_short - short_closed) * short_price
            )
            for short_closed in range(max_short + 1)
        ]
        for long_closed in range(max_long + 1)
    ]
    # Exposure right after closing ``long_closed`` long lots (a sale).
    after_long_fill = [
        abs((remaining_long - long_closed) * long_price - remaining_short * short_price)
        for long_closed in range(max_long + 1)
    ]
    # Exposure right after closing ``short_closed`` short lots (a buy-back).
    after_short_fill = [
        abs(remaining_long * long_price - (remaining_short - short_closed) * short_price)
        for short_closed in range(max_short + 1)
    ]

    for node in frontier:
        base_peak = node.peak if node.peak > window_start else window_start
        base_spend = node.spend
        for long_closed in range(max_long + 1):
            # Closing a long lot is a sale (income); closing a short lot is a
            # buy-back (spend).
            spend_after_long = base_spend - long_closed * long_price
            peak_after_long = base_peak
            if long_closed and after_long_fill[long_closed] > peak_after_long:
                peak_after_long = after_long_fill[long_closed]
            row = after_both[long_closed]
            for short_closed in range(max_short + 1):
                spend = spend_after_long + short_closed * short_price
                peak = peak_after_long
                if row[short_closed] > peak:
                    peak = row[short_closed]
                if short_closed and after_short_fill[short_closed] > peak:
                    peak = after_short_fill[short_closed]
                key = (remaining_long - long_closed, remaining_short - short_closed)
                children.setdefault(key, []).append(
                    _Node(spend, peak, node, long_closed, short_closed, index)
                )
    return children


def _run_dp(open_long: int, open_short: int, windows: list[WindowQuote]) -> dict:
    """Run the Pareto DP and return the terminal frontier plus statistics."""

    first_quote = windows[0]
    root = _Node(
        spend=0,
        peak=_exposure(open_long, open_short, first_quote),
        parent=None,
        long_closed=0,
        short_closed=0,
        window_index=-1,
    )
    states: dict[tuple[int, int], list[_Node]] = {(open_long, open_short): [root]}
    stats: dict = {"windows": len(windows), "transitions": 0, "frontiers": []}

    for index, quote in enumerate(windows):
        next_states: dict[tuple[int, int], list[_Node]] = {}
        transitions = 0
        for (remaining_long, remaining_short), frontier in states.items():
            for key, children in _expand_state(
                remaining_long, remaining_short, frontier, quote, index
            ).items():
                bucket = next_states.setdefault(key, [])
                bucket.extend(children)
                transitions += len(children)
        states = {key: _prune_frontier(nodes) for key, nodes in next_states.items()}
        stats["transitions"] += transitions
        stats["frontiers"].append(
            {
                "window_index": index,
                "states": len(states),
                "transitions": transitions,
                "nodes_kept": sum(len(frontier) for frontier in states.values()),
                "largest_frontier": max((len(f) for f in states.values()), default=0),
            }
        )

    return {"states": states, "stats": stats}


def solve(
    open_long_lots: int,
    open_short_lots: int,
    max_net_spend_cents: int,
    windows: list[WindowQuote],
) -> SolveOutcome:
    """Find the lowest-peak full close-out whose net spend fits the budget."""

    window_count = len(windows)
    empty_stats: dict = {"windows": window_count, "transitions": 0, "frontiers": []}

    if open_long_lots == 0 and open_short_lots == 0:
        plan = Plan(tuple((0, 0) for _ in range(window_count)), 0, 0)
        return SolveOutcome(
            status="optimal",
            message="期初无持仓，无需平仓（净支出 0 分，敞口峰值 0 分）。",
            plan=plan,
            cheapest_full_close=plan,
            remaining_open_long_lots=0,
            remaining_open_short_lots=0,
            stats=empty_stats,
        )

    if window_count == 0:
        return SolveOutcome(
            status="cannot_fully_close",
            message=(
                "无法完全平仓：没有可用交易窗口，期初多头 "
                f"{open_long_lots} 手、空头 {open_short_lots} 手仍未平。"
            ),
            plan=None,
            cheapest_full_close=None,
            remaining_open_long_lots=open_long_lots,
            remaining_open_short_lots=open_short_lots,
            stats=empty_stats,
        )

    result = _run_dp(open_long_lots, open_short_lots, windows)
    final_states: dict[tuple[int, int], list[_Node]] = result["states"]
    terminal: Optional[list[_Node]] = final_states.get((0, 0))
    stats: dict = result["stats"]

    if not terminal:
        # Diagnose the closest-to-flat terminal state so the trader knows which
        # leg cannot be retired with the given windows.
        best_state = min(
            final_states,
            key=lambda state: (state[0] + state[1], state[0], state[1]),
        )
        return SolveOutcome(
            status="cannot_fully_close",
            message=(
                "无法完全平仓：在给定窗口的可平手数与可执行顺序下，"
                f"两腿不能同时减到 0 手（最接近的终态为多头 {best_state[0]} 手、"
                f"空头 {best_state[1]} 手）。"
            ),
            plan=None,
            cheapest_full_close=None,
            remaining_open_long_lots=best_state[0],
            remaining_open_short_lots=best_state[1],
            stats=stats,
        )

    cheapest_node = min(terminal, key=lambda node: (node.spend, node.peak))
    cheapest = Plan(
        window_closes=_reconstruct(cheapest_node, window_count),
        net_spend_cents=cheapest_node.spend,
        peak_exposure_cents=cheapest_node.peak,
    )

    affordable = [node for node in terminal if node.spend <= max_net_spend_cents]
    if not affordable:
        return SolveOutcome(
            status="budget_infeasible",
            message=(
                "预算内无法清仓：存在完全平仓方案，但最低净支出为 "
                f"{cheapest_node.spend} 分"
                f"（{cheapest_node.spend / 100:.2f} 元），"
                f"超过总净支出上限 {max_net_spend_cents} 分。"
            ),
            plan=None,
            cheapest_full_close=cheapest,
            remaining_open_long_lots=0,
            remaining_open_short_lots=0,
            stats=stats,
        )

    chosen = min(affordable, key=lambda node: (node.peak, node.spend))
    plan = Plan(
        window_closes=_reconstruct(chosen, window_count),
        net_spend_cents=chosen.spend,
        peak_exposure_cents=chosen.peak,
    )
    return SolveOutcome(
        status="optimal",
        message=(
            "已找到完全平仓计划："
            f"净支出 {chosen.spend} 分，敞口峰值 {chosen.peak} 分，"
            f"在总净支出上限 {max_net_spend_cents} 分之内。"
        ),
        plan=plan,
        cheapest_full_close=cheapest,
        remaining_open_long_lots=0,
        remaining_open_short_lots=0,
        stats=stats,
    )
