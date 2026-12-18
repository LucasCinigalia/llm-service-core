"""Custo estimado de cada chamada, a partir dos tokens e da tabela de preços."""

from collections.abc import Mapping

from app.domain.llm import ChatResponse, Cost, ModelPricing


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
