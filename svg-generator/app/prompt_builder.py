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
