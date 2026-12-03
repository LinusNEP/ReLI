"""ReLI documentation (https://linusnep.github.io/ReLI/)."""

from __future__ import annotations

import html
import re
import sys
import types
import typing
from pathlib import Path

import yaml

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT / "src"))

import reli  # noqa: E402
from reli.config import ReLIConfig  # noqa: E402

# -- Project ---------------------------------------------------------------------------
project = "ReLI"
author = "Linus Nwankwo"
copyright = "2025-2026, Chair of Cyber-Physical Systems, Montanuniversität Leoben"
release = reli.__version__
version = ".".join(release.split(".")[:2])

# -- General ---------------------------------------------------------------------------
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "_generated/*.md"]
myst_enable_extensions = ["colon_fence", "deflist", "attrs_inline", "attrs_block"]
myst_heading_anchors = 3
suppress_warnings = ["myst.header"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_mock_imports = [
    "torch", "transformers", "cv2", "PIL", "roslibpy", "fastapi", "starlette", "uvicorn",
    "faster_whisper", "sentence_transformers", "pyrealsense2", "ultralytics", "anthropic",
    "google",
]
copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

# -- HTML ------------------------------------------------------------------------------
from sphinx.builders.html import StandaloneHTMLBuilder  # noqa: E402

# Animated figures are lossless WebP; "media/<name>.*" resolves to them.
StandaloneHTMLBuilder.supported_image_types = [
    *StandaloneHTMLBuilder.supported_image_types,
    "image/webp",
]

html_theme = "sphinx_rtd_theme"
html_title = "ReLI Documentation"
html_baseurl = "https://linusnep.github.io/ReLI/"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
    "style_external_links": True,
    "prev_next_buttons_location": "bottom",
}
html_context = {
    "display_github": True,
    "github_user": "LinusNEP",
    "github_repo": "ReLI",
    "github_version": "main",
    "conf_py_path": "/docs/",
}


# -- Pages -------------------------------------------------------------------
def _type_name(annotation) -> str:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        return " \\| ".join(f"`{a}`" for a in args)
    if origin in (typing.Union, types.UnionType):
        return " \\| ".join(_type_name(a) for a in args if a is not type(None)) + " \\| null"
    if origin in (list, dict):
        return f"{origin.__name__}[{', '.join(_type_name(a) for a in args)}]"
    return getattr(annotation, "__name__", str(annotation))


def _default(field) -> str:
    value = field.get_default(call_default_factory=True)
    if hasattr(value, "model_dump"):
        return ""
    if isinstance(value, list) and len(str(value)) > 60:
        return f"{len(value)} entries"
    return f"`{value!r}`" if value not in (None, {}) else ("`null`" if value is None else "`{}`")


def _write_config_reference(path: Path) -> None:
    from pydantic import BaseModel

    lines: list[str] = []

    def section(model: type[BaseModel], prefix: str) -> None:
        rows, nested = [], []
        for name, field in model.model_fields.items():
            if name == "base_dir":
                continue
            ann = field.annotation
            if isinstance(ann, type) and issubclass(ann, BaseModel):
                nested.append((f"{prefix}{name}", ann))
                continue
            desc = (field.description or "").replace("|", "\\|")
            rows.append(f"| `{name}` | {_type_name(ann)} | {_default(field)} | {desc} |")
        if rows:
            lines.extend([f"### `{prefix.rstrip('.') or 'top level'}`", "",
                          "| Key | Type | Default | Description |", "|---|---|---|---|",
                          *rows, ""])
        for key, sub in nested:
            section(sub, key + ".")

    section(ReLIConfig, "")
    path.write_text("\n".join(lines), encoding="utf-8")


_YOUTUBE_ID = re.compile(r"(?:v=|youtu\.be/|embed/|shorts/)([\w-]{11})|^([\w-]{11})$")


def _write_videos(path: Path) -> None:
    entries = yaml.safe_load((DOCS / "videos.yaml").read_text(encoding="utf-8")) or []
    blocks = []
    for entry in entries:
        match = _YOUTUBE_ID.search(str(entry.get("youtube") or "").strip())
        if not match:
            continue
        video_id = match.group(1) or match.group(2)
        caption = html.escape(entry.get("caption", ""))
        blocks.append(
            '<figure class="reli-video">'
            f'<iframe src="https://www.youtube-nocookie.com/embed/{video_id}" title="{caption}" '
            'loading="lazy" allow="encrypted-media; picture-in-picture; fullscreen" '
            "allowfullscreen></iframe>"
            f"<figcaption>{caption}</figcaption></figure>")
    if not blocks:
        path.write_text(
            "Demonstration videos are available on the "
            "[ReLI project page](https://sites.google.com/view/relimultlingual/overview).\n",
            encoding="utf-8")
        return
    path.write_text("```{raw} html\n<div class=\"reli-video-grid\">\n" + "\n".join(blocks)
                    + "\n</div>\n```\n", encoding="utf-8")


_generated = DOCS / "_generated"
_generated.mkdir(exist_ok=True)
_write_config_reference(_generated / "config_reference.md")
_write_videos(_generated / "videos.md")
