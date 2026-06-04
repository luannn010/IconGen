# IconGen MCP Server

MCP server wrapper exposing SVG icon generation as LLM-callable tools.

## Prerequisites

- The Part 1 FastAPI service must be running at http://127.0.0.1:8000
- `mcp[cli]` must be installed (`pip install "mcp[cli]>=1.0.0"`)

## Install

```bash
cd svg-generator
pip install -r requirements.txt   # includes mcp[cli]
```

## Run the MCP server

```bash
cd svg-generator
python -m icongen_mcp.server
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ICONGEN_API_BASE` | `http://127.0.0.1:8000` | URL of the FastAPI generation service |

## Register in Claude Desktop (claude_desktop_config.json)

```json
{
  "mcpServers": {
    "icongen": {
      "command": "python",
      "args": ["-m", "icongen_mcp.server"],
      "cwd": "/absolute/path/to/svg-generator",
      "env": {
        "ICONGEN_API_BASE": "http://127.0.0.1:8000"
      }
    }
  }
}
```

## Register in Claude Code (.claude/mcp.json)

```json
{
  "mcpServers": {
    "icongen": {
      "command": "python",
      "args": ["-m", "icongen_mcp.server"],
      "cwd": "/absolute/path/to/svg-generator"
    }
  }
}
```

## Tools

### generate_svg_icon

Arguments:
- `prompt` (string, required) — Describe the icon. May mention colors for composition, but `color_palette` controls actual SVG fill colors.
- `name` (string, required) — Filename base, no extension (e.g. `home-icon`)
- `profile` (string, required) — `flat-icon` | `filled-icon` | `outline-icon`
- `color_palette` (array of strings, 1–4, required) — Hex colors `#rrggbb`. SOURCE OF TRUTH for SVG colors.
- `export_sizes` (array of ints, all >= 16, default `[512, 128, 64, 32, 16]`) — PNG export sizes
- `export_path` (string, relative only) — Output path under sandbox root
- `seed` (int, optional) — For reproducibility

Returns: SVG string, svg_path, png_paths, seed, metadata

### batch_generate_svg_icons

Arguments:
- `profile`, `color_palette`, `background`, `export_sizes`, `export_path` — same as above (shared for all items)
- `items` (array of `{name, prompt, seed?}`, required) — one entry per icon

Returns: per-item results and any errors

## Example tool-call JSON (generate_svg_icon)

```json
{
  "tool": "generate_svg_icon",
  "arguments": {
    "prompt": "home",
    "name": "home-icon",
    "profile": "flat-icon",
    "color_palette": ["#2563eb"],
    "export_sizes": [512, 128, 64, 32, 16],
    "export_path": "my-project/icons"
  }
}
```

## Example tool-call JSON (batch_generate_svg_icons)

```json
{
  "tool": "batch_generate_svg_icons",
  "arguments": {
    "profile": "flat-icon",
    "color_palette": ["#2563eb", "#1d4ed8"],
    "export_sizes": [512, 64, 32],
    "export_path": "my-project/icons",
    "items": [
      {"name": "home", "prompt": "home"},
      {"name": "star", "prompt": "star"},
      {"name": "gear", "prompt": "settings gear"},
      {"name": "user", "prompt": "person silhouette"}
    ]
  }
}
```

## Important notes

- `color_palette` is the **source of truth** for SVG fill colors — the prompt's color words guide composition only.
- `export_path` must be **relative** (no absolute paths, no `..`).
- `seed` is optional; the resolved seed is always returned in metadata for reproducibility.
