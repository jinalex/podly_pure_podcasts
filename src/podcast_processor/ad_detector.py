"""Which ad detector a processing run uses. Kept free of app imports."""

import os


def ad_detector_name() -> str:
    """``jev`` (TypeSafe Jev) or ``llm`` (Podly's built-in LLM classifier).

    ``AD_DETECTOR`` wins when set; otherwise Jev is used whenever
    ``TYPESAFE_API_KEY`` is present.
    """
    explicit = os.environ.get("AD_DETECTOR", "").strip().lower()
    if explicit in ("jev", "llm"):
        return explicit
    return "jev" if os.environ.get("TYPESAFE_API_KEY") else "llm"
