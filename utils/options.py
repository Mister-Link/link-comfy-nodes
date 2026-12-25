"""Checks for dropdown inputs."""
from __future__ import annotations

from collections.abc import Sequence


def check_option(value: str, name: str, options: Sequence[str]) -> None:
    """Refuse a value that is not in the dropdown.

    ComfyUI does this itself for most workflows, but not for nodes that lead to a dynamic
    input such as those of Save To Zip, so an outdated saved value can still arrive.
    """
    if value not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}; received {value!r}.")
