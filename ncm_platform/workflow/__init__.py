"""Durable NCM engineering-cycle workflow controls (P1).

This package contains the offline, stdlib-first implementation of the
Software Engineering Workflow controls required by the engineering cycle:

* :mod:`workflow.schema_validator` -- handoff schema, path, phase-inventory
  and canonical model-digest validation.
* :mod:`workflow.sysml_trace` -- pure-Python SysML v2 trace extraction and
  requirement/verification coverage checking with an honest optional
  ``sysmlv2tool`` wrapper.
* :mod:`workflow.ledger` -- serialized-lock durable SQLite state ledger with
  idempotent replay, lifecycle transition guards, role isolation and durable
  incidents.
* :mod:`workflow.monitor` -- Git inbox reconciliation engine and CLI.

All modules are import-safe with the Python standard library alone.  The
optional ``jsonschema`` accelerator is used when installed but never required.
"""

from __future__ import annotations

__all__ = [
    "WORKFLOW_VERSION",
    "schema_validator",
    "sysml_trace",
    "ledger",
    "monitor",
]

#: Version string recorded in durable acknowledgments and receipts.
WORKFLOW_VERSION = "ncm-workflow/1.0.0"