"""Central configuration — all locked metrics live here.
Callers cannot override generation parameters."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ICONGEN_", env_file=".env")

    # Model
    sd_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    sd_local_path: str = ""  # if set, load from local safetensors instead

    # Optional style LoRA (SD 1.5 only). Leave lora_repo blank to disable.
    # When set, the pipeline loads the LoRA at startup and applies it at lora_scale.
    # lora_trigger (if any) is prepended to every prompt.
    lora_repo: str = ""           # HF repo id, e.g. "artificialguybr/icons-redmond-..."
    lora_weight_name: str = ""    # filename in repo, e.g. "IconsRedmond15V-Icons.safetensors"
    lora_scale: float = 0.8
    lora_trigger: str = ""        # activation keyword prepended to the prompt

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    # Filesystem sandbox
    allowed_output_root: Path = Path("./outputs")
    profiles_dir: Path = Path("./profiles")

    # Locked generation metrics — NOT settable by callers
    generation_width: int = 512
    generation_height: int = 512
    batch_size: int = 1
    scheduler_name: str = "dpm++2m"

    # VTracer locked defaults (profiles can override)
    vtracer_filter_speckle: int = 8
    vtracer_corner_threshold: int = 60
    vtracer_segment_length: int = 4
    vtracer_colormode: str = "binary"

    # Minimum export size
    min_export_size: int = 16

    # Idle hibernation — 0 or negative disables auto-unload
    idle_unload_seconds: int = 300

    # Debug: when true, dump raw SD output + cleaned image + pixel stats per generation.
    # Enable with ICONGEN_DEBUG_DUMP=1 to diagnose pipeline issues.
    debug_dump: bool = False


settings = Settings()
