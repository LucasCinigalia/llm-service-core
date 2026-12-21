from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.domain.llm import Cost, ModelPricing, TokenPrices, Usage, format_usd

# Haiku 5.5 (página oficial de preços, 2026-12)
HAIKU = ModelPricing(
    standard=TokenPrices(
        input=Decimal("0.10"),
        output=Decimal("0.50"),
        cache_write=Decimal("0.125"),
        cache_read=Decimal("0.01"),
    ),
    long_context=TokenPrices(
        input=Decimal("0.50"),
        output=Decimal("2.50"),
        cache_write=Decimal("0.625"),
        cache_read=Decimal("0.05"),
    ),
    long_context_threshold_tokens=100_000,
)


def test_cost_of_a_simple_request() -> None:
    cost = HAIKU.cost_of(Usage(input_tokens=2_000, output_tokens=500))

    assert cost.input_usd == Decimal("0.0002")  # 2.000 x US$ 0,10 / 1M
    assert cost.output_usd == Decimal("0.00025")  # 500 x US$ 0,50 / 1M
    assert cost.total_usd == Decimal("0.00045")


def test_cached_tokens_are_priced_separately() -> None:
    # 10.000 de entrada: 8.000 lidos do cache, 1.000 gravados, 1.000 "normais".
    usage = Usage(
        input_tokens=10_000, output_tokens=0, cache_read_tokens=8_000, cache_write_tokens=1_000
    )

    cost = HAIKU.cost_of(usage)

    assert cost.input_usd == Decimal("0.0001")
    assert cost.cache_read_usd == Decimal("0.00008")  # 10x mais barato que entrada normal
    assert cost.cache_write_usd == Decimal("0.000125")  # 1,25x a entrada normal
    without_cache = HAIKU.cost_of(Usage(input_tokens=10_000, output_tokens=0))
    assert cost.total_usd < without_cache.total_usd


@pytest.mark.parametrize(
    ("input_tokens", "expected_output_price"),
    [(100_000, Decimal("0.50")), (100_001, Decimal("2.50"))],
)
def test_long_prompts_switch_the_whole_request_to_the_higher_tier(
    input_tokens: int, expected_output_price: Decimal
) -> None:
    cost = HAIKU.cost_of(Usage(input_tokens=input_tokens, output_tokens=1_000_000))

    # O limite é ESTRITAMENTE "acima de 100K" e muda até o preço da saída.
    assert cost.output_usd == expected_output_price


def test_long_context_threshold_counts_cached_tokens_too() -> None:
    usage = Usage(input_tokens=150_000, output_tokens=0, cache_read_tokens=140_000)

    cost = HAIKU.cost_of(usage)

    assert cost.cache_read_usd == Decimal("0.007")  # 140.000 x US$ 0,05 (preço do tier alto)


def test_models_without_tiers_use_standard_prices() -> None:
    flat = ModelPricing(standard=HAIKU.standard)

    cost = flat.cost_of(Usage(input_tokens=500_000, output_tokens=0))

    assert cost.input_usd == Decimal("0.05")


def test_cache_tokens_cannot_exceed_input_tokens() -> None:
    with pytest.raises(ValidationError, match="cache tokens"):
        Usage(input_tokens=10, output_tokens=0, cache_read_tokens=8, cache_write_tokens=5)


def test_usage_and_cost_can_be_summed() -> None:
    usage = Usage(input_tokens=10, output_tokens=5, cache_read_tokens=2) + Usage(
        input_tokens=1, output_tokens=1
    )
    cost = HAIKU.cost_of(Usage(input_tokens=1000, output_tokens=0)) + HAIKU.cost_of(
        Usage(input_tokens=0, output_tokens=1000)
    )

    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (11, 6, 2)
    assert cost.total_usd == Decimal("0.0006")


def test_decimal_keeps_money_exact_where_float_drifts() -> None:
    one_request = HAIKU.cost_of(Usage(input_tokens=1, output_tokens=0))  # US$ 0,0000001

    total = sum((one_request for _ in range(1_000_000)), start=Cost.zero())

    assert total.total_usd == Decimal("0.1")  # exatamente 10 centavos
    assert sum(0.0000001 for _ in range(1_000_000)) != 0.1  # em float, não


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (Decimal("6E-7"), "0.0000006"),  # str() daria "6E-7"
        (Decimal("0.000"), "0"),  # str() daria "0.000"
        (Decimal(0), "0"),
        (Decimal("-0"), "0"),
        (Decimal("0.0000046"), "0.0000046"),
        (Decimal("1.50"), "1.5"),
        (Decimal("1E+2"), "100"),  # str() daria "1E+2"
        (Decimal("12"), "12"),  # inteiro sem ponto: zeros à direita são significativos
    ],
)
def test_format_usd_is_fixed_point_and_canonical(amount: Decimal, expected: str) -> None:
    assert format_usd(amount) == expected


def test_format_usd_round_trips_exactly() -> None:
    amount = HAIKU.cost_of(Usage(input_tokens=6, output_tokens=8)).total_usd

    assert Decimal(format_usd(amount)) == amount
