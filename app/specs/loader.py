"""
app/specs/loader.py
--------------------
Spec-driven configuration loader (TempSpec layer).

The spec layer separates *what the system does* from *how it is coded*.
Specs are YAML files in app/specs/ that control:
  - routing_spec.yaml    – query routing rules and thresholds
  - guardrail_spec.yaml  – allowed/blocked patterns, output policies
  - tool_policy_spec.yaml – per-tool access controls and rate limits
  - demo_scenarios.yaml  – pre-built demo queries with expected routes

Specs are loaded once at startup and cached. To hot-reload, call
load_all_specs() again (useful for staging environments).

Design rationale:
  Putting policy in YAML rather than code means:
  - Ops teams can tune behaviour without redeploying.
  - Policies are auditable (diffable, version-controlled).
  - Demo scenarios can be updated independently of application code.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import structlog
import yaml

log = structlog.get_logger(__name__)

# Root directory of the specs folder
SPECS_DIR = Path(__file__).parent

# Global spec registry (populated by load_all_specs)
_specs: dict[str, Any] = {}


def load_spec(filename: str) -> dict:
    """Load a single YAML spec file by filename.

    Args:
        filename: Filename relative to app/specs/ (e.g. 'routing_spec.yaml').

    Returns:
        Parsed YAML as a Python dict. Returns {} if file not found.
    """
    path = SPECS_DIR / filename
    if not path.exists():
        log.warning("spec.file_not_found", path=str(path))
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        log.debug("spec.loaded", filename=filename, keys=list(data.keys()))
        return data
    except yaml.YAMLError as exc:
        log.error("spec.yaml_parse_error", filename=filename, error=str(exc))
        return {}
    except OSError as exc:
        log.error("spec.read_error", filename=filename, error=str(exc))
        return {}


def load_all_specs() -> None:
    """Load all known spec files into the global registry.

    Called at application startup (lifespan handler in main.py).
    """
    global _specs
    spec_files = [
        "routing_spec.yaml",
        "guardrail_spec.yaml",
        "tool_policy_spec.yaml",
        "demo_scenarios.yaml",
    ]
    loaded = {}
    for filename in spec_files:
        key = filename.replace(".yaml", "")
        loaded[key] = load_spec(filename)

    _specs = loaded
    log.info("specs.all_loaded", specs=list(_specs.keys()))


def get_spec(name: str) -> dict:
    """Return a loaded spec by key name (without .yaml extension).

    Example:
        routing = get_spec("routing_spec")
        threshold = routing.get("confidence_threshold", 0.7)
    """
    if not _specs:
        # Lazy load if startup hook wasn't called (e.g. in tests)
        load_all_specs()
    return _specs.get(name, {})


def load_prompt_template(name: str) -> str:
    """Load a prompt template from app/specs/prompt_templates/.

    Args:
        name: Template filename (e.g. 'condition_check_fewshot.md').

    Returns:
        Template text, or empty string if not found.
    """
    path = SPECS_DIR / "prompt_templates" / name
    if not path.exists():
        log.warning("prompt_template.not_found", path=str(path))
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        log.error("prompt_template.read_error", name=name, error=str(exc))
        return ""
