"""Smoke test — hits the live running API and saves outputs locally.

Requires: uvicorn app.main:app running at http://127.0.0.1:8000

Run: python scripts/test_generate.py
"""
import json
import sys
import httpx

BASE = "http://127.0.0.1:8000"


def check(label, resp):
    if resp.status_code != 200:
        print(f"FAIL [{label}]: HTTP {resp.status_code}\n{resp.text[:400]}")
        sys.exit(1)
    data = resp.json()
    safe_data = {k: v for k, v in data.items() if k != "svg"}
    print(f"OK   [{label}]: {json.dumps(safe_data, indent=2)[:300]}")
    return data


def main():
    with httpx.Client(timeout=120) as client:
        # Health check
        check("GET /health", client.get(f"{BASE}/health"))

        # Profiles
        check("GET /profiles", client.get(f"{BASE}/profiles"))

        # Generate flat icon — single color
        check("POST /generate-svg flat", client.post(f"{BASE}/generate-svg", json={
            "prompt": "home",
            "name": "test-home",
            "profile": "flat-icon",
            "color_palette": ["#2563eb"],
            "export_sizes": [512, 64, 32],
            "export_path": "test-output",
        }))

        # Generate outline icon — two colors
        check("POST /generate-svg outline", client.post(f"{BASE}/generate-svg", json={
            "prompt": "settings gear",
            "name": "test-gear",
            "profile": "outline-icon",
            "color_palette": ["#111827", "#6b7280"],
            "export_sizes": [128, 32],
            "export_path": "test-output",
        }))

        # Batch generate
        check("POST /batch-generate-svg", client.post(f"{BASE}/batch-generate-svg", json={
            "profile": "filled-icon",
            "color_palette": ["#16a34a"],
            "export_sizes": [64, 32],
            "export_path": "test-output",
            "items": [
                {"name": "test-star", "prompt": "star"},
                {"name": "test-heart", "prompt": "heart"},
            ],
        }))

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
