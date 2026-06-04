"""Assemble the final prompt from a style profile + user text.

build_prompt(profile: dict, user_prompt: str) -> (full_prompt: str, negative_prompt: str)
"""


def build_prompt(profile: dict, user_prompt: str) -> tuple[str, str]:
    """Return (full_prompt, negative_prompt) by applying profile affixes.

    Raises ValueError if user_prompt is blank.
    Raises KeyError if profile is missing required keys.
    """
    cleaned = user_prompt.strip()
    if not cleaned:
        raise ValueError("prompt must not be empty or whitespace-only")

    full_prompt = profile["style_prefix"] + cleaned + profile["style_suffix"]
    negative_prompt = profile["negative_prompt"]
    return full_prompt, negative_prompt


def apply_trigger(prompt: str, trigger: str | None) -> str:
    """Prepend a LoRA activation keyword to the prompt.

    Returns the prompt unchanged if `trigger` is empty/None. The trigger goes first
    because LoRA activation keywords are conventionally placed at the start.
    """
    if not trigger or not trigger.strip():
        return prompt
    return f"{trigger.strip()}, {prompt}"
