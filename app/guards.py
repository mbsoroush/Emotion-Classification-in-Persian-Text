"""Advisory checks on a text. They never block a request: the answer carries warnings instead.

No language-detection library is needed: the models are Persian-only, so the share of Persian-script
letters is a good enough signal and easy to explain.
"""
NOT_PERSIAN = "not_persian"      # the text is mostly not written in Persian script
TRUNCATED = "truncated"          # the text is longer than the models read, so its end was ignored

MIN_PERSIAN_SHARE = 0.5


def _is_persian_script(ch: str) -> bool:
    return "\u0600" <= ch <= "\u06ff" or "\ufb50" <= ch <= "\ufdff" or "\ufe70" <= ch <= "\ufeff"


def persian_share(text: str) -> float:
    """Share of the letters that are Arabic/Persian script (0.0 when there are no letters at all)."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(_is_persian_script(ch) for ch in letters) / len(letters)


def input_warnings(text: str, truncated: bool = False) -> list:
    warnings = []
    if persian_share(text) < MIN_PERSIAN_SHARE:
        warnings.append(NOT_PERSIAN)
    if truncated:
        warnings.append(TRUNCATED)
    return warnings
