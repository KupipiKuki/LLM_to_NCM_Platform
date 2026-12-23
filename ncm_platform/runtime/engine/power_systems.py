"""Package routing and opt-in, Git-pinned Power Systems reference context."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Collection


SKILL_REVISION = "88e39a281f3836645dd39b3444f0a763f7861349"
_CATALOG_DIR = "power_systems_library/references"
_PACKAGES = re.compile(r"\b(?:pandapower|pypsa|altdss|opendssdirect|dss_python)\b", re.I)
_GRID_WORK = re.compile(
    r"\b(?:y[-_ ]?bus|power[-_ ]flow|slack[-_ ](?:bus|angle)|"
    r"(?:radial|distribution|resistive)[-_ ](?:dc[-_ ])?feeder|"
    r"line[-_ ]reactance|transformer[-_ ](?:impedance|winding)|"
    r"(?:three[-_ ]phase|electrical)[-_ ](?:load|loss|current|power))\b",
    re.I,
)
_CATALOGS = {
    "core_p4": "37191b29892848262b9bcba2b64da53fbe9f12c5a6eb614820c187804374312b",
    "pandapower_p2": "9191ff0e529eeda5d561e8ae31f88fdda17a687044074ef8f0bc499accfae3d8",
    "pypsa_p3": "138e88a1179d0c945ad42f48548e3b260ac0a12b5d8420ee31fc5ccc18cc28a5",
}

# Only reference records are eligible. Examples, golden output and tests stay outside this index.
_TOPICS = {
    "mp.p4.dc_power_flow.1": r"\b(?:dc|lossless)\s+power[- ]flow\b",
    "mp.p4.dc_power_flow.2": r"\b(?:dc|lossless)\s+power[- ]flow\b",
    "mp.issue.unsuccessful-runpf": r"\b(?:convergence|unconverged|converged|slack bus|island(?:ed|ing)?)\b",
    "pp.issue.unsupplied-bus": r"\b(?:unsupplied|unenergized|unreachable|disconnected|island(?:ed|ing)?)\b",
    "pp.create_empty_network": r"\b(?:create empty network|empty network|base mva)\b",
    "pp.create_bus": r"\b(?:create bus|nominal voltage|vn kv)\b",
    "pp.create_ext_grid": r"\b(?:create ext grid|external grid|slack setpoint)\b",
    "pp.create_line_from_parameters": r"\b(?:line from parameters|ohm/km|nF/km|max i ka)\b",
    "pp.create_load": r"\b(?:reactive power|consumer sign|mvar)\b",
    "pp.runpp": r"\b(?:balanced ac|runpp|converg(?:e[ds]?|ence))\b",
    "pp.result.bus.vm": r"\b(?:bus voltage|p\.u\. voltage|voltage magnitudes?|res bus|vm pu)\b",
    "pp.unsupplied_buses": r"\b(?:unsupplied buses|disconnected from supply|open switches)\b",
    "pp.create_switch": r"\b(?:create switch|add a switch|line switch|create a switch)\b",
    "pypsa.network.pf": r"\b(?:nonlinear ac|converg(?:e[ds]?|ence)|subnetwork)\b",
    "pypsa.network.add": r"\b(?:add a bus|add a component|network\.add|add bus)\b",
    "pypsa.network.lpf": r"\b(?:linear power flow|linear ac power flow|lpf)\b",
    "pypsa.network.set_snapshots": r"\b(?:set snapshots|replace snapshots|set snapshot labels)\b",
    "pypsa.network.optimize": r"\b(?:optimi[sz]e|highs|termination condition)\b",
    "pypsa.snapshot_weightings.objective": r"\b(?:snapshot weights?|snapshot weightings|objective weights?|weighted objective)\b",
    "pypsa.buses_t.v_mag_pu": r"\b(?:bus voltage|v mag pu)\b",
    "pypsa.generators_t.p": r"\b(?:dispatch|generators t\.p)\b",
}


def grid_route(prompt: str, available_experts: Collection[str] | None) -> bool:
    # Keep API schema and UI work with their own classifiers, even in feeder applications.
    return (
        (available_experts is None or "grid" in available_experts)
        and not re.search(r"\b(?:fastapi|pydantic|html|css|api schema)\b", prompt, re.I)
        and bool(_PACKAGES.search(prompt) or _GRID_WORK.search(prompt))
    )


def route_for_package(prompt: str, available_experts: Collection[str] | None) -> str | None:
    if available_experts is None or "fastapi_backend" in available_experts:
        if re.search(
            r"(?:^|\n)\s*#\s*FastAPI\s*:|\bfrom fastapi import\b|\bFastAPI\(|"
            r"@(?:app|router)\.(?:get|post|put|delete|patch)\b",
            prompt,
            re.I,
        ):
            return "fastapi_backend"
    if available_experts is None or "api_schema_contracts" in available_experts:
        if re.search(r"(?:^|\n)\s*#\s*API Schema\s*:|\bclass\s+\w+\s*\(\s*BaseModel\s*\)|pydantic", prompt, re.I):
            return "api_schema_contracts"
    return "grid" if grid_route(prompt, available_experts) else None


class PowerSystemsReferences:
    def __init__(self, checkout: Path):
        self.records = {}
        for catalog, digest in _CATALOGS.items():
            path = f"{_CATALOG_DIR}/{catalog}.json"
            raw = subprocess.check_output(
                ["git", "-C", str(checkout), "cat-file", "blob", f"{SKILL_REVISION}:{path}"],
            )
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Power Systems reference digest mismatch for {path}")
            for entry in json.loads(raw)["records"]:
                if entry["id"] in _TOPICS:
                    if "io_contract" in entry:
                        from runtime.io_contract import validate_io_contract

                        validate_io_contract(entry["io_contract"])
                    self.records[entry["id"]] = entry
        if self.records.keys() != _TOPICS.keys():
            raise ValueError("Power Systems reference selection is incomplete")

    def select(self, expert: str, header: str) -> list[dict]:
        if expert != "grid":
            return []
        packages = {match.group().lower() for match in _PACKAGES.finditer(header)}
        hits = []
        for record_id, pattern in _TOPICS.items():
            record = self.records[record_id]
            platform = record["platform"].lower()
            if packages and platform not in packages:
                continue
            if not packages and record_id not in {
                "mp.p4.dc_power_flow.1", "mp.issue.unsuccessful-runpf", "pp.issue.unsupplied-bus",
            }:
                continue
            if re.search(pattern, header.replace("_", " "), re.I):
                hits.append(record)
        if packages:
            hits.sort(key=lambda record: "io_contract" not in record)
        return hits[:2]

    def condition(self, engine, expert: str, header: str, packed):
        hits = self.select(expert, header)
        if not hits or not hasattr(packed, "prompt_text"):
            return packed, []
        pool = engine.registry.get_pool_for_expert(expert)
        # Add context only to model input. Leave function prefix, verifier, and returned code untouched.
        for count in range(len(hits), 0, -1):
            lines = [
                f"# Reference ({row['platform']} {row['version_scope']}): {row['summary']}"
                for row in hits[:count]
            ]
            for row in hits[:count]:
                if "usage_note" in row:
                    usage = row["usage_note"]
                    lines.extend("# " + part for part in (usage["import"], usage["call"], usage["guidance"]) if part)
                elif "io_contract" in row:
                    from runtime.io_contract import format_io_contract

                    lines.extend("# " + line for line in format_io_contract(row["io_contract"]).splitlines())
            context = "# Use references only for concepts applicable to the requested interface.\n"
            prompt = context + "\n".join(lines) + "\n" + packed.prompt_text
            token_count = len(pool.hf_tokenizer.encode(prompt, add_special_tokens=False))
            if token_count <= max(64, pool.vq_config.seq_len - 32):
                return replace(packed, prompt_text=prompt), [row["id"] for row in hits[:count]]
        return packed, []
