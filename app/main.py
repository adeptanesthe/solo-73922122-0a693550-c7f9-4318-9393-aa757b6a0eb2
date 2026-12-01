"""FastAPI app: offline trial calculation for unwinding a paired position."""

from __future__ import annotations

from fastapi import FastAPI

from .evaluator import evaluate_plan
from .samples import SAMPLE_REQUEST
from .schemas import (
    PlanSummary,
    SampleResponse,
    SelfCheck,
    SolveRequest,
    SolveResponse,
    UncloseableSummary,
    WindowPlan,
)
from .solver import (
    MAX_OPEN_LOTS_PER_LEG,
    MAX_WINDOWS,
    Plan,
    WindowQuote,
    solve,
)

NOTES = [
    "所有金额均为整数分；敞口 = |剩余多头市值 - 剩余空头市值|，按当窗报价计。",
    "敞口在每窗开始时（按当窗报价）以及每笔成交后立即计算。",
    "同窗两腿都成交时，先卖后买与先买后卖两种顺序及其间的半平敞口都计入峰值。",
    "净支出 = 全程回补支出 - 全程卖出收入；它是对全程求和，不是逐窗预算。",
    "目标：在净支出上限内找到完全平仓（两腿都归零）且敞口峰值最低的计划；"
    "峰值相同则取净支出较低者。",
    "每腿期初至多 12 手，最多 24 个窗口，每窗每腿只能按当窗报价成交一次。",
    "求解器使用精确的动态规划（按剩余持仓维护 (净支出, 峰值) 帕累托前沿），"
    "不是启发式。",
]

app = FastAPI(
    title="配对交易拆腿平仓 · 离线试算",
    version="0.1.0",
    description=(
        "离线试算：给定期初多空手数、总净支出上限和依次到来的合成交易窗口，"
        "在预算内寻找敞口峰值最低的完全平仓计划。\n\n"
        "打开 `POST /solve`，点 **Try it out**，即可用示例请求直接试跑。"
    ),
)


def _plan_summary(plan: Plan | None) -> PlanSummary | None:
    if plan is None:
        return None
    return PlanSummary(
        window_closes=[[long_lots, short_lots] for long_lots, short_lots in plan.window_closes],
        net_spend_cents=plan.net_spend_cents,
        peak_exposure_cents=plan.peak_exposure_cents,
    )


def _solve_request(request: SolveRequest) -> SolveResponse:
    quotes = [
        WindowQuote(
            long_price_cents=window.long_price_cents,
            long_closable_lots=window.long_closable_lots,
            short_price_cents=window.short_price_cents,
            short_closable_lots=window.short_closable_lots,
        )
        for window in request.windows
    ]
    outcome = solve(
        open_long_lots=request.open_long_lots,
        open_short_lots=request.open_short_lots,
        max_net_spend_cents=request.max_net_spend_cents,
        windows=quotes,
    )

    close_plan = None
    self_check = None
    if outcome.plan is not None:
        evaluation = evaluate_plan(
            quotes,
            request.open_long_lots,
            request.open_short_lots,
            outcome.plan.window_closes,
        )
        close_plan = []
        for detail in evaluation.windows:
            close_plan.append(
                WindowPlan(
                    long_closed_lots=detail.long_closed_lots,
                    short_closed_lots=detail.short_closed_lots,
                    long_price_cents=detail.long_price_cents,
                    short_price_cents=detail.short_price_cents,
                    open_long_before=detail.open_long_before,
                    open_short_before=detail.open_short_before,
                    exposure_at_window_start_cents=(
                        detail.exposure_at_window_start_cents
                    ),
                    exposure_if_short_filled_first_cents=(
                        detail.exposure_if_short_filled_first_cents
                    ),
                    exposure_if_long_filled_first_cents=(
                        detail.exposure_if_long_filled_first_cents
                    ),
                    exposure_after_fills_cents=detail.exposure_after_fills_cents,
                    open_long_after=detail.open_long_after,
                    open_short_after=detail.open_short_after,
                    buyback_cents=detail.buyback_cents,
                    sale_cents=detail.sale_cents,
                    net_spend_this_window_cents=detail.net_spend_this_window_cents,
                )
            )
        matches = (
            evaluation.net_spend_cents == outcome.plan.net_spend_cents
            and evaluation.peak_exposure_cents == outcome.plan.peak_exposure_cents
            and evaluation.complete
        )
        self_check = SelfCheck(
            net_spend_cents=evaluation.net_spend_cents,
            peak_exposure_cents=evaluation.peak_exposure_cents,
            complete=evaluation.complete,
            matches_solver=matches,
        )

    return SolveResponse(
        status=outcome.status,
        message=outcome.message,
        close_plan=close_plan,
        plan_summary=_plan_summary(outcome.plan),
        cheapest_full_close=_plan_summary(outcome.cheapest_full_close),
        remaining_position=(
            UncloseableSummary(
                remaining_open_long_lots=outcome.remaining_open_long_lots,
                remaining_open_short_lots=outcome.remaining_open_short_lots,
            )
            if outcome.status == "cannot_fully_close"
            else None
        ),
        self_check=self_check,
        limits={
            "max_open_lots_per_leg": MAX_OPEN_LOTS_PER_LEG,
            "max_windows": MAX_WINDOWS,
        },
        notes=NOTES,
    )


@app.get("/health", tags=["ops"], summary="健康检查")
def health() -> dict:
    return {"status": "ok"}


@app.get(
    "/sample-request",
    response_model=SolveRequest,
    tags=["trial"],
    summary="合成样例请求（可直接复制到 POST /solve）",
)
def sample_request() -> SolveRequest:
    return SAMPLE_REQUEST


@app.post(
    "/solve",
    response_model=SolveResponse,
    tags=["trial"],
    summary="离线试算：预算内敞口峰值最低的完全平仓计划",
)
def solve_endpoint(request: SolveRequest) -> SolveResponse:
    return _solve_request(request)


@app.get(
    "/sample-run",
    response_model=SampleResponse,
    tags=["trial"],
    summary="用内置合成样例直接试跑",
)
def sample_run() -> SampleResponse:
    return SampleResponse(request=SAMPLE_REQUEST, result=_solve_request(SAMPLE_REQUEST))
