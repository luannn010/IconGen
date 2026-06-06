"""Tests for SVG tidying (viewBox injection, precision, transform cleanup).

These cover tidy_svg, a pure-string function — no VTracer/GPU needed.
Run: cd svg-generator && pytest tests/test_vectorize.py -v
"""
from app.vectorize import tidy_svg


VTRACER_SAMPLE = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!-- Generator: visioncortex VTracer 0.6.12 -->\n'
    '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="512" height="512">\n'
    '<path d="M0 0 C0.8660385131835966 0.004441223144524997 1.7320770263671932 '
    '0.008882446289064205 5.5966796875 0.013916015625 Z " fill="#000000" '
    'transform="translate(0,0)"/>\n'
    '</svg>\n'
)


def test_injects_viewbox_when_missing():
    out = tidy_svg(VTRACER_SAMPLE)
    assert 'viewBox="0 0 512 512"' in out


def test_preserves_existing_viewbox():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><path d="M0 0 Z" fill="#000"/></svg>'
    out = tidy_svg(svg)
    assert out.count("viewBox") == 1
    assert 'viewBox="0 0 64 64"' in out


def test_removes_noop_translate_transform():
    out = tidy_svg(VTRACER_SAMPLE)
    assert "translate(0,0)" not in out
    assert "transform=" not in out


def test_rounds_coordinate_precision():
    out = tidy_svg(VTRACER_SAMPLE, precision=2)
    # The long 16-decimal numbers must be gone
    assert "0.8660385131835966" not in out
    assert "0.004441223144524997" not in out
    # A rounded value should appear
    assert "0.87" in out


def test_shrinks_file_size():
    out = tidy_svg(VTRACER_SAMPLE, precision=2)
    assert len(out) < len(VTRACER_SAMPLE)


def test_keeps_svg_well_formed():
    out = tidy_svg(VTRACER_SAMPLE)
    assert out.count("<svg") == 1
    assert "</svg>" in out
    assert "<path" in out
    assert 'fill="#000000"' in out  # fills untouched
