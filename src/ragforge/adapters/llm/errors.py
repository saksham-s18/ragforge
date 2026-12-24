"""Error classification shared by the LLM adapters."""


def model_retired(status_code: int, body: object) -> bool:
    """The provider does not serve this model (any more): the request itself is fine.

    Groq answers 404 ``model_not_found`` or 400 ``model_decommissioned``, OpenAI 404. The
    caller treats it like an outage, so that a retired model fails over instead of failing
    every query.
    """
    return status_code == 404 or "model_decommissioned" in str(body)


__all__ = ["model_retired"]
