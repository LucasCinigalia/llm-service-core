from decimal import Decimal

from app.core.config import default_model_prices
from app.domain.llm import ChatResponse, StopReason, Usage
from app.services.costs import CostCalculator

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
