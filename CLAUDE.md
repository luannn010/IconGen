# CLAUDE.md — IconGen Project

## Superpowers

This project uses the **Superpowers** skill system. Every Claude Code session in this repo MUST follow these rules:

### Mandatory: Check for skills before ANY action

Before writing a single line of code, answering a question, or exploring the codebase, invoke the `Skill` tool to check for relevant skills. Even a 1% chance a skill applies means you MUST invoke it.

```
REQUIRED ORDER:
1. Skill: superpowers:using-superpowers   ← every session, first thing
2. Skill: superpowers:brainstorming       ← before building any feature
3. Skill: superpowers:writing-plans       ← before implementing multi-step tasks
4. Skill: superpowers:executing-plans     ← when executing a saved plan inline
5. Skill: superpowers:test-driven-development  ← before writing implementation code
6. Skill: superpowers:systematic-debugging     ← before proposing any fix
7. Skill: superpowers:verification-before-completion ← before marking anything done
8. Skill: superpowers:requesting-code-review   ← before merging/completing features
```

### Skills that apply to this project

| Situation | Skill |
|-----------|-------|
| Starting any session | `superpowers:using-superpowers` |
| Adding a feature / new component | `superpowers:brainstorming` → `superpowers:writing-plans` |
| Implementing a plan | `superpowers:executing-plans` or `superpowers:subagent-driven-development` |
| Writing implementation code | `superpowers:test-driven-development` |
| Hitting a bug / test failure | `superpowers:systematic-debugging` |
| Finishing work, before done | `superpowers:verification-before-completion` |
| Code review time | `superpowers:requesting-code-review` |
| Multi-file parallel tasks | `superpowers:dispatching-parallel-agents` |
| Git branching for features | `superpowers:using-git-worktrees` |

### Red flags — stop and invoke a skill if you think:

- "This is just a simple change" — check anyway
- "I need more context first" — skills come BEFORE exploration
- "I remember how this works" — skills evolve, always re-read
- "I'll just fix this one thing" — check BEFORE doing anything

---

## Project Overview

**IconGen** — FastAPI SVG icon generation service + MCP server wrapper.

- Generates SVG icons from text prompts via Stable Diffusion 1.5
- Vectorizes and recolors output using VTracer + SVGO
- Exposed as MCP tools for LLM callers
- Target: NVIDIA RTX 3050 8GB VRAM, CUDA, Linux

## Project Structure

```
svg-generator/          ← FastAPI service (Part 1)
  app/
    main.py             ← FastAPI routes
    config.py           ← All settings and locked metrics
    backends/
      base.py           ← ModelBackend interface
      diffusers_backend.py ← SD 1.5 FP16 implementation
    model_manager.py    ← Single warm pipeline instance
    prompt_builder.py   ← profile prefix/suffix assembly
    image_cleanup.py    ← grayscale/threshold/despeckle
    recolor.py          ← color_palette → SVG fills
    vectorize.py        ← VTracer + SVGO
    raster_export.py    ← SVG → multi-size PNGs
    asset_store.py      ← sandboxed writes + metadata
    safety.py           ← safe_resolve path guard
  profiles/*.json       ← flat-icon, filled-icon, outline-icon
  outputs/              ← sandbox root (ALLOWED_OUTPUT_ROOT)
  scripts/
    download_model.py   ← one-time model prefetch
    test_generate.py    ← smoke test curl equivalent
  tests/
    test_safety.py      ← path traversal unit tests
  mcp/                  ← MCP server wrapper (Part 2)
    server.py
    client.py
    README.md
docs/superpowers/plans/ ← implementation plans live here
```

## Key Invariants

1. **Model loads ONCE at startup** — never reload per request
2. **`color_palette` is the source of truth for color** — not the prompt
3. **Transparent background throughout** — no white fill, ever
4. **All writes go through `safe_resolve()`** — no exceptions
5. **Locked generation metrics** — not settable by callers (in config/profiles)
6. **Minimum export size: 16px** — reject below

## Plans Location

All implementation plans: `docs/superpowers/plans/`

Current plans:
- `2026-06-04-part1-fastapi-service.md`
- `2026-06-04-part2-mcp-server.md`

## Tech Stack

- **FastAPI** + uvicorn (localhost only, 127.0.0.1:8000)
- **Diffusers** (SD 1.5, FP16, DPM++ 2M scheduler)
- **Pillow** + **OpenCV** (image cleanup)
- **VTracer** (PNG → SVG vectorization)
- **SVGO** via Node.js (SVG optimization)
- **cairosvg** (SVG → transparent PNG export)
- **mcp** SDK (Python, MCP server)
- Model ID: `stable-diffusion-v1-5/stable-diffusion-v1-5` (public, ungated)
