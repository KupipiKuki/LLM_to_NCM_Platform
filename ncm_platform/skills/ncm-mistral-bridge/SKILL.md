---
name: ncm-mistral-bridge
description: Use the NCM Platform Mistral Vibe bridge to request read-only QA, audit, or delivery drafts and validate the returned role receipt.
---

# NCM Mistral bridge

Use the NCM Platform's [Mistral Vibe bridge guide](../../docs/MISTRAL_CLI_BRIDGE.md) to locate `ncm-mistral` and select a configured Vibe alias. If this skill has been copied outside the repository, open `ncm_platform/docs/MISTRAL_CLI_BRIDGE.md` in the NCM Platform checkout.

- Use `ncm-qaqc` for test and acceptance findings, `ncm-auditor` for independent evidence review, and `ncm-delivery` for drafts. The bridge uses read-only role dispatch. The calling agent applies any authorized edits after reviewing the draft or findings.
- Run `ncm-mistral health` to check the CLI. Pass an exact Vibe alias with `--model` and the relevant Git checkout with `--cwd`. For independent review, use the separate aliases and Vibe profiles prescribed by the project handoff.
- Scope each brief to a concrete deliverable and the minimum files the role needs. Ask for findings with file references and checks performed. Keep sealed benchmark tasks out of development briefs.
- Use the receipt only when `ok` and `scope_check.ok` are true and `parsed.model_alias` matches `requested_model`. Inspect `parsed.errors` and `stderr_tail` on failure. Treat returned findings as advisory and validate them against the project tests and source.
