import re

HEX_PATTERN = re.compile(r"#?([0-9a-fA-F]{1,6})")


def parse_hex_color(
    text: str, fallback: tuple[int, int, int] = (0, 0, 0)
) -> tuple[int, int, int]:
    """Convert a hex color such as "#FF8000" or "#F80" into an RGB tuple (0-255)."""
    match = HEX_PATTERN.fullmatch((text or "").strip())
    if not match:
        return fallback
    digits = match[1]
    if len(digits) == 3:
        digits = "".join(digit * 2 for digit in digits)
    return tuple(bytes.fromhex(digits.zfill(6)))


def parse_color_value(value: str | int) -> tuple[int, str, str]:
    """Read a hex or 24-bit integer color and return it as (integer, "#RRGGBB", "r, g, b").

    Anything with up to six hex digits counts as hex, so "123456" is #123456.
    """
    text = str(value).strip()
    match = HEX_PATTERN.fullmatch(text)
    try:
        number = int(match[1], 16) if match else int(text)
    except ValueError:
        number = -1
    if not 0 <= number <= 0xFFFFFF:
        return 0, "Invalid", "0, 0, 0"
    red, green, blue = number.to_bytes(3, "big")
    return number, f"#{number:06X}", f"{red}, {green}, {blue}"
