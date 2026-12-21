"""Custo estimado de cada chamada, a partir dos tokens e da tabela de preços."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.domain.llm import ChatResponse, Cost, ModelPricing, Usage, format_usd


class CostCalculator:
    def __init__(self, prices: Mapping[str, ModelPricing]) -> None:
        self._prices = dict(prices)

    def pricing_for(self, model: str) -> ModelPricing | None:
        """Preço pelo nome exato ou, senão, pelo prefixo mais longo que casar.

        Providers costumam devolver o nome com versão/data (``gpt-6-luna-2026-01-01``); o prefixo
        mais longo evita que ``gpt-6`` "ganhe" de ``gpt-6-luna``.
        """
        if model in self._prices:
            return self._prices[model]
        matches = [name for name in self._prices if model.startswith(name)]
        return self._prices[max(matches, key=len)] if matches else None

    def cost_of(self, response: ChatResponse) -> Cost | None:
        pricing = self.pricing_for(response.model)
        return pricing.cost_of(response.usage) if pricing else None


@dataclass(frozen=True)
class SpendSummary:
    """Uso e custo SOMADOS de várias chamadas (tentativas de correção, voltas do loop de tools).

    ``cost`` é ``None`` se alguma chamada não tiver preço: um total parcial pareceria completo
    e esconderia o gasto real.
    """

    calls: int
    usage: Usage
    cost: Cost | None

    @classmethod
    def of(cls, responses: Sequence[ChatResponse]) -> "SpendSummary":
        usage = sum((r.usage for r in responses), start=Usage(input_tokens=0, output_tokens=0))
        costs = [r.cost for r in responses]
        total = (
            sum((c for c in costs if c is not None), start=Cost.zero())
            if all(c is not None for c in costs)
            else None
        )
        return cls(calls=len(responses), usage=usage, cost=total)

    def log_fields(self) -> dict[str, object]:
        return {
            "calls": self.calls,
            "total_input_tokens": self.usage.input_tokens,
            "total_output_tokens": self.usage.output_tokens,
            "total_cost_usd": format_usd(self.cost.total_usd) if self.cost else None,
        }
