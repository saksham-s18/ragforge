"""Estimated cost of model calls."""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field


class LLMPrice(BaseModel):
    """US dollars per million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)


class LLMPrices:
    """Prices by ``provider/model``.

    List prices without discounts for cached input or batches, so estimates are rather too high.
    """

    def __init__(self, prices: Mapping[str, LLMPrice] | None = None) -> None:
        self._prices = {name.casefold(): price for name, price in (prices or {}).items()}

    def cost_nano_usd(
        self, provider: str, model: str, input_tokens: int, output_tokens: int
    ) -> int | None:
        """Cost in billionths of a dollar, or None if the model has no price."""
        price = self._prices.get(f"{provider}/{model}".casefold())
        if price is None:
            return None
        # Dollars per million tokens are thousands of nano dollars per token.
        return round((input_tokens * price.input + output_tokens * price.output) * 1000)


__all__ = ["LLMPrice", "LLMPrices"]
