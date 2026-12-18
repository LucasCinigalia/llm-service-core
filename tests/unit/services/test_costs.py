from decimal import Decimal

from app.core.config import default_model_prices
from app.domain.llm import ChatResponse, Cost, StopReason, Usage
from app.services.costs import CostCalculator, SpendSummary

calculator = CostCalculator(default_model_prices())


def response(model: str) -> ChatResponse:
    return ChatResponse(
        content="x",
        model=model,
        provider="p",
        stop_reason=StopReason.END_TURN,
        # 100K de entrada: ainda no tier normal do Haiku (o tier alto é ACIMA de 100K).
        usage=Usage(input_tokens=100_000, output_tokens=1_000_000),
    )


def test_prices_known_models() -> None:
    cost = calculator.cost_of(response("claude-haiku-5-5"))

    assert cost is not None
    assert cost.total_usd == Decimal("0.51")  # US$ 0,01 de entrada + US$ 0,50 de saída


def test_matches_dated_model_names_by_prefix() -> None:
    assert calculator.pricing_for("claude-sonnet-5-5-20261201") is not None


def test_longest_prefix_wins() -> None:
    prices = default_model_prices()
    custom = CostCalculator(
        {"gpt-6": prices["fake-model"], "gpt-6-luna": prices["claude-opus-5-5"]}
    )

    assert custom.pricing_for("gpt-6-luna-2026-01-01") == prices["claude-opus-5-5"]


def test_unknown_models_have_no_cost() -> None:
    assert calculator.cost_of(response("gpt-6-luna")) is None


# --- Soma de várias chamadas -----------------------------------------------------------------


def priced(cost_usd: str | None, input_tokens: int = 100) -> ChatResponse:
    cost = (
        Cost(
            input_usd=Decimal(cost_usd),
            cache_write_usd=Decimal(0),
            cache_read_usd=Decimal(0),
            output_usd=Decimal(0),
        )
        if cost_usd is not None
        else None
    )
    return response("claude-haiku-5-5").model_copy(
        update={"usage": Usage(input_tokens=input_tokens, output_tokens=10), "cost": cost}
    )


def test_spend_summary_adds_usage_and_cost() -> None:
    spend = SpendSummary.of([priced("0.001", 100), priced("0.002", 300)])

    assert spend.calls == 2
    assert spend.usage.input_tokens == 400
    assert spend.usage.output_tokens == 20
    assert spend.cost is not None
    assert spend.cost.total_usd == Decimal("0.003")


def test_spend_summary_has_no_cost_if_any_call_is_unpriced() -> None:
    # Um total parcial pareceria completo — e esconderia o gasto real.
    spend = SpendSummary.of([priced("0.001"), priced(None)])

    assert spend.cost is None
    assert spend.usage.input_tokens == 200  # os tokens continuam somados
