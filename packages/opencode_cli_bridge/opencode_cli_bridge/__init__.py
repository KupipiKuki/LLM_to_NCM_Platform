"""Standalone headless Python bridge for OpenCode Desktop CLI."""

from opencode_cli_bridge.cli import (
    check_health,
    check_write_scope,
    dispatch_role,
    find_opencode_cli,
    main,
    parse_opencode_json_stream,
    parse_session_export,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "find_opencode_cli",
    "parse_opencode_json_stream",
    "parse_session_export",
    "check_write_scope",
    "dispatch_role",
    "check_health",
    "main",
]
