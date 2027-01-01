import re

HEX_PATTERN = re.compile(r"#?([0-9a-fA-F]{1,6})")
RGB_PATTERN = re.compile(r"(?:rgb)?\s*[(\[]?\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})\s*[)\]]?", re.I)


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


def parse_any_color(value: str | int) -> tuple[int, int, int]:
    """Read a hex, rgb or 24-bit integer color and return it as RGB (0-255).

    A number is always a 24-bit color. As text, up to six hex digits count as hex, like in
    parse_color_value. Raises ValueError instead of guessing when it can't read the color.
    """
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFF:
            return tuple(value.to_bytes(3, "big"))
    else:
        text = str(value).strip()
        rgb = RGB_PATTERN.fullmatch(text)
        if rgb and all(int(part) <= 255 for part in rgb.groups()):
            return tuple(int(part) for part in rgb.groups())
        if re.fullmatch(r"#[0-9a-fA-F]{3}", text):
            return parse_hex_color(text)
        number, name, _ = parse_color_value(text)
        if name != "Invalid":
            return tuple(number.to_bytes(3, "big"))
    raise ValueError(
        f"Could not read the color {value!r}. Use hex (#537CA6), rgb (83, 124, 166) "
        "or a 24-bit number (5471398)."
    )
