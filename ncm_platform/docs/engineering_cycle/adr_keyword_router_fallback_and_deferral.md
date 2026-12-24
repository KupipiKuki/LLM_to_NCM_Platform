# ADR: Retain Keyword Classifier Fallback & `route_for_package` Deferral Contract

- **Status:** Accepted (Binding Interim Architect Ruling — Mistral 5 Flash, `mistral-5-0-flash`, session `069a4dcd-cef2-b36e-93c2-f3def5f76f1a`, 2026-12-23)
- **Context:** During reconciliation of `main` (`c99c3a2`, `"Documentation and project status"`) with `research/us-specialist-backbone` (`c718a26`), Qwen3.8 Flash's independent audit identified **Finding F2**: `c99c3a2` deleted the `fastapi_backend` and `api_schema_contracts` keyword-route blocks in `NCMInferenceEngine.route_expert` (`ncm_platform/runtime/engine/inference.py`) while inserting `route_for_package` (`ncm_platform/runtime/engine/power_systems.py`), whose `grid_route` explicitly defers to those FastAPI and API-schema classifiers.

## Decision

1. **Controller-Assisted Planning Is Primary for Qualified Serving:** Qualified multi-step serving (`one_controller_planner_plus_26_ministral_specialists`) routes explicitly via the controller planner (`requested_expert` → direct specialist execution), bypassing the keyword classifier chain.
2. **Keyword Classifier Chain Retained as Direct/Unplanned Fallback:** `NCMInferenceEngine.route_expert` remains active as the fallback router for direct, unplanned, or `"auto"` inference calls.
3. **Restore `fastapi_backend` and `api_schema_contracts` Keyword Routes & Preserve `route_for_package` Deferral:** Both keyword-route blocks are restored at their original chain position (immediately after `security_sast_hardening` and before `structured_data_extract`), keeping the `route_for_package` insertion intact. `route_for_package` deferral to `fastapi_backend` and `api_schema_contracts` is intentional and must be preserved.
4. **Governance:** Any future removal or deprecation of keyword-router blocks requires a separate, explicit ADR and corresponding updates to `power_systems.py` deferral logic.

## Consequences

- Repairs the broken internal deferral contract between `power_systems.route_for_package` and `NCMInferenceEngine.route_expert`.
- Zero behavioral change on qualified controller-assisted serving paths (which specify `requested_expert` directly).
- Preserves backward compatibility for `"auto"`-routed FastAPI and Pydantic v2 schema requests.
