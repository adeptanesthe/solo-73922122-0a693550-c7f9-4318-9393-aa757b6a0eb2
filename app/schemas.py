"""Pydantic contracts for the offline paired-trade close-out endpoint."""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field

from .solver import MAX_OPEN_LOTS_PER_LEG, MAX_WINDOWS


class WindowInput(BaseModel):
    """One synthetic trading window, in arrival order."""

    model_config = ConfigDict(extra="forbid")

    long_price_cents: int = Field(
        ..., ge=0, description="多头腿每手卖出价（整数分）"
    )
    long_closable_lots: int = Field(
        ..., ge=0, le=MAX_OPEN_LOTS_PER_LEG, description="该窗多头最多可平手数"
    )
    short_price_cents: int = Field(
        ..., ge=0, description="空头腿每手回补价（整数分）"
    )
    short_closable_lots: int = Field(
        ..., ge=0, le=MAX_OPEN_LOTS_PER_LEG, description="该窗空头最多可平手数"
    )


class SolveRequest(BaseModel):
    """Close both legs completely across a sequence of windows."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "open_long_lots": 4,
                    "open_short_lots": 4,
                    "max_net_spend_cents": 1200,
                    "windows": [
                        {
                            "long_price_cents": 10100,
                            "long_closable_lots": 2,
                            "short_price_cents": 9900,
                            "short_closable_lots": 2,
                        },
                        {
                            "long_price_cents": 10000,
                            "long_closable_lots": 3,
                            "short_price_cents": 10000,
                            "short_closable_lots": 3,
                        },
                        {
                            "long_price_cents": 9900,
                            "long_closable_lots": 3,
                            "short_price_cents": 10100,
                            "short_closable_lots": 3,
                        },
                        {
                            "long_price_cents": 10200,
                            "long_closable_lots": 4,
                            "short_price_cents": 9800,
                            "short_closable_lots": 4,
                        },
                    ],
                }
            ]
        },
    )

    open_long_lots: int = Field(
        ..., ge=0, le=MAX_OPEN_LOTS_PER_LEG, description="期初多头手数"
    )
    open_short_lots: int = Field(
        ..., ge=0, le=MAX_OPEN_LOTS_PER_LEG, description="期初空头手数"
    )
    max_net_spend_cents: int = Field(
        ..., ge=0, description="总净支出上限（整数分）"
    )
    windows: List[WindowInput] = Field(
        ...,
        max_length=MAX_WINDOWS,
        description=f"依次到来的合成交易窗口，最多 {MAX_WINDOWS} 个",
    )


class WindowPlan(BaseModel):
    long_closed_lots: int = Field(..., description="该窗多头平仓手数")
    short_closed_lots: int = Field(..., description="该窗空头平仓手数")
    long_price_cents: int
    short_price_cents: int
    open_long_before: int
    open_short_before: int
    exposure_at_window_start_cents: int
    exposure_if_short_filled_first_cents: int | None = Field(
        None, description="同窗先卖空头（空头先成交）后的中间敞口"
    )
    exposure_if_long_filled_first_cents: int | None = Field(
        None, description="同窗先买回多头（多头先成交）后的中间敞口"
    )
    exposure_after_fills_cents: int
    open_long_after: int
    open_short_after: int
    buyback_cents: int = Field(..., description="该窗回补支出")
    sale_cents: int = Field(..., description="该窗卖出收入")
    net_spend_this_window_cents: int = Field(..., description="该窗净支出")


class PlanSummary(BaseModel):
    window_closes: List[List[int]] = Field(
        ..., description="各窗 [多头平仓手数, 空头平仓手数]，顺序与请求一致"
    )
    net_spend_cents: int
    peak_exposure_cents: int


class UncloseableSummary(BaseModel):
    """Best-effort terminal position when a full close-out is impossible."""

    remaining_open_long_lots: int = Field(
        ..., description="最接近清仓的终态多头剩余手数"
    )
    remaining_open_short_lots: int = Field(
        ..., description="最接近清仓的终态空头剩余手数"
    )


class SelfCheck(BaseModel):
    """Independent replay of the returned plan (must match the DP numbers)."""

    net_spend_cents: int
    peak_exposure_cents: int
    complete: bool
    matches_solver: bool


class SolveResponse(BaseModel):
    status: Literal["optimal", "budget_infeasible", "cannot_fully_close"]
    message: str
    close_plan: List[WindowPlan] | None
    plan_summary: PlanSummary | None
    cheapest_full_close: PlanSummary | None = Field(
        None, description="最低净支出的完全平仓方案（有解时与最优计划比较）"
    )
    remaining_position: UncloseableSummary | None = Field(
        None,
        description="仅当无法完全平仓时：最接近清仓的终态剩余多空手数",
    )
    self_check: SelfCheck | None
    limits: dict
    notes: List[str]


class SampleResponse(BaseModel):
    request: SolveRequest
    result: SolveResponse
