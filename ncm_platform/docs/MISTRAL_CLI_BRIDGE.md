# Mistral Vibe CLI bridge

Use `ncm-mistral` for read-only QA/QC, audit, and delivery drafts with a Vibe-configured model. The worker returns its response and session metadata to the caller. The caller retains responsibility for evidence validation and the existing handoff and approval process. Use a separate configured `--vibe-agent` and model alias for each independent role when workflow policy requires distinct identities.

The bridge locates `vibe` on `PATH` or uses `MISTRAL_VIBE_CLI_PATH`. Authenticate through Vibe's normal setup. Pass a Vibe alias explicitly with `--model`. The name can differ from its OpenCode `provider/model` ID. The bridge checks the selected alias in Vibe's export. `health` checks the local executable and version.

From `ncm_platform`, with `--cwd` pointing to the Git checkout:

```powershell
python -m workflow.mistral_bridge health
python -m workflow.mistral_bridge dispatch --agent ncm-auditor --model <vibe-alias> --cwd .. --prompt-file <review-brief>
```

An installed NCM package exposes the same commands through `ncm-mistral`. For workflow callers, import `dispatch_role` from `workflow.mistral_bridge`. Check `ok`, `scope_check`, and the reported model alias before consuming `parsed.parsed_json`. The role name and Vibe profile request are reported separately from observed session metadata. `parsed.tool_effects` records the display title and state where Vibe emits a tool effect. The bridge enables only the file-reading tool, uses Vibe's `ask` policy, applies a deadline and turn limit, and checks tracked Git state and new status entries after the session.

For Codex, use the [NCM Mistral bridge skill](../skills/ncm-mistral-bridge/SKILL.md). The `ncm-delivery` role returns a draft in its receipt. The calling agent can apply approved changes and run the tests in the target checkout. For expert cluster pilots, keep implementation briefs and blind evaluation fixtures separate.

[Mistral Vibe CLI documentation](https://docs.mistral.ai/vibe/code/cli/work-with-cli)
