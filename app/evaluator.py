"""Replay a plan against the exposure rules and recompute net spend and peak.

This is deliberately independent of the DP recurrences: it walks the windows
in order, re-marking every position at the window's own prices.  Tests use it
to verify solver output; the API exposes it as a self-check block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .solver import WindowQuote


@dataclass(frozen=True)
class WindowEvaluation:
    window_index: int
    long_closed_lots: int
    short_closed_lots: int
    long_price_cents: int
    short_price_cents: int
    open_long_before: int
    open_short_before: int
    exposure_at_window_start_cents: int
    exposure_if_short_filled_first_cents: int | None
    exposure_if_long_filled_first_cents: int | None
    exposure_after_fills_cents: int
    open_long_after: int
    open_short_after: int
    buyback_cents: int
    sale_cents: int
    net_spend_this_window_cents: int


@dataclass(frozen=True)
class Evaluation:
    net_spend_cents: int
    peak_exposure_cents: int
    windows: tuple[WindowEvaluation, ...]
    complete: bool
    remaining_open_long_lots: int
    remaining_open_short_lots: int


def _market(
    long_lots: int, short_lots: int, quote: WindowQuote
) -> tuple[int, int]:
    return (
        long_lots * quote.long_price_cents,
        short_lots * quote.short_price_cents,
    )


def _gap(long_lots: int, short_lots: int, quote: WindowQuote) -> int:
    long_value, short_value = _market(long_lots, short_lots, quote)
    return abs(long_value - short_value)


def evaluate_plan(
    windows: Sequence[WindowQuote],
    open_long_lots: int,
    open_short_lots: int,
    closes: Iterable[tuple[int, int]],
) -> Evaluation:
    """Replay ``closes`` and return net spend, peak exposure, and details."""

    closes = tuple(closes)
    if len(closes) != len(windows):
        raise ValueError("plan must supply one close pair per window")

    open_long = open_long_lots
    open_short = open_short_lots
    peak: int | None = None
    net_spend = 0
    details: list[WindowEvaluation] = []

    for index, (quote, (long_closed, short_closed)) in enumerate(zip(windows, closes)):
        before_long, before_short = open_long, open_short
        if long_closed < 0 or short_closed < 0:
            raise ValueError(f"window {index}: negative close lots")
        if long_closed > open_long or short_closed > open_short:
            raise ValueError(f"window {index}: closing more lots than open")
        if long_closed > quote.long_closable_lots:
            raise ValueError(f"window {index}: over long closable lots")
        if short_closed > quote.short_closable_lots:
            raise ValueError(f"window {index}: over short closable lots")

        start_exposure = _gap(open_long, open_short, quote)
        # Closing a long is a sale; closing a short is a buy-back.
        after_short = (
            _gap(open_long, open_short - short_closed, quote) if short_closed else None
        )
        after_long = (
            _gap(open_long - long_closed, open_short, quote) if long_closed else None
        )
        end_exposure = _gap(open_long - long_closed, open_short - short_closed, quote)

        measured = [start_exposure, end_exposure]
        if short_closed:
            measured.append(after_short)
        if long_closed:
            measured.append(after_long)
        window_peak = max(measured)
        peak = window_peak if peak is None else max(peak, window_peak)

        sale_cents = long_closed * quote.long_price_cents
        buyback_cents = short_closed * quote.short_price_cents
        window_net = buyback_cents - sale_cents
        net_spend += window_net

        open_long -= long_closed
        open_short -= short_closed
        details.append(
            WindowEvaluation(
                window_index=index,
                long_closed_lots=long_closed,
                short_closed_lots=short_closed,
                long_price_cents=quote.long_price_cents,
                short_price_cents=quote.short_price_cents,
                open_long_before=before_long,
                open_short_before=before_short,
                exposure_at_window_start_cents=start_exposure,
                exposure_if_short_filled_first_cents=after_short,
                exposure_if_long_filled_first_cents=after_long,
                exposure_after_fills_cents=end_exposure,
                open_long_after=open_long,
                open_short_after=open_short,
                buyback_cents=buyback_cents,
                sale_cents=sale_cents,
                net_spend_this_window_cents=window_net,
            )
        )

    complete = open_long == 0 and open_short == 0
    return Evaluation(
        net_spend_cents=net_spend,
        peak_exposure_cents=peak if peak is not None else 0,
        windows=tuple(details),
        complete=complete,
        remaining_open_long_lots=open_long,
        remaining_open_short_lots=open_short,
    )
