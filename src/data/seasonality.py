from pandas.tseries.frequencies import to_offset

_OLD_TO_NEW_FREQ_BASE = {
    "Y": "YE",
    "A": "YE",
    "Q": "QE",
    "M": "ME",
    "H": "h",
    "T": "min",
    "S": "s",
    "U": "us",
}


def parse_offset(freq: str):

    base, _, anchor = freq.partition("-")
    split = next((i for i, c in enumerate(base) if not c.isdigit()), len(base))
    mult, code = base[:split], base[split:]
    new_code = _OLD_TO_NEW_FREQ_BASE.get(code, code)
    anchor_suffix = f"-{anchor}" if anchor else ""
    return to_offset(f"{mult}{new_code}{anchor_suffix}")


def seasonal_period(freq: str) -> int:

    offset = parse_offset(freq)
    try:
        seconds = offset.nanos / 1e9
    except ValueError:
        name = type(offset).__name__
        if name == "Week":
            return 1
        if name.startswith("Month"):
            return 12
        if name.startswith("Quarter"):
            return 4
        return 1
    if seconds < 86400:
        return round(86400 / seconds)
    if seconds == 86400:
        return 7
    return 1
