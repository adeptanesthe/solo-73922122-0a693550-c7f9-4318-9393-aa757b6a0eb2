"""Built-in synthetic sample used by GET /sample-run and /sample-request."""

from __future__ import annotations

from .schemas import SolveRequest, WindowInput

SAMPLE_REQUEST = SolveRequest(
    open_long_lots=4,
    open_short_lots=4,
    max_net_spend_cents=1200,
    windows=[
        WindowInput(
            long_price_cents=10100,
            long_closable_lots=2,
            short_price_cents=9900,
            short_closable_lots=2,
        ),
        WindowInput(
            long_price_cents=10000,
            long_closable_lots=3,
            short_price_cents=10000,
            short_closable_lots=3,
        ),
        WindowInput(
            long_price_cents=9900,
            long_closable_lots=3,
            short_price_cents=10100,
            short_closable_lots=3,
        ),
        WindowInput(
            long_price_cents=10200,
            long_closable_lots=4,
            short_price_cents=9800,
            short_closable_lots=4,
        ),
    ],
)
