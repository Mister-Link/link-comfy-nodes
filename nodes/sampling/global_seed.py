from __future__ import annotations

MAX_SEED = 2**50  # where ComfyUI's own randomize stops; web/globalSeed.js has it too


class GlobalSeedNode:
    """Gives every seed in the workflow one value. web/globalSeed.js does the work when a run starts."""

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "sampling"
    DESCRIPTION = "Sets the seed of every node in the workflow each time you run it."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": ("INT", {"default": 0, "min": 0, "max": MAX_SEED}),
                "action": (
                    [
                        "fixed",
                        "increment",
                        "decrement",
                        "randomize",
                        "increment for each node",
                        "decrement for each node",
                        "randomize for each node",
                    ],
                    {"tooltip": "What happens to the seed before each run."},
                ),
                "last_seed": ("STRING", {"default": "", "tooltip": "The seed before this one."}),
            }
        }

    def run(self, **_) -> dict:
        return {}
