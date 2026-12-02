"""
Phase 2 Corpus Builder (`v2.5.0`) for Specialist #14 (`sql_analytics`):
Generates `data/train_v5/pool_a_sql_analytics.jsonl` (2,400 SQLite analytical queries)
across 12 training-only schemas completely disjoint from `SQL-001..010` in
`benchmarks/eval_specialists_v25.jsonl`.
Every single row is executed live against `:memory:` SQLite via `verify_sql_candidate`,
validated <= 512 tokens, and checked for 0% benchmark leakage.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from tokenizers import Tokenizer

from runtime.engine.verifiers import verify_sql_candidate


ROOT_DIR = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT_DIR / "benchmarks"
TRAIN_DIR = ROOT_DIR / "data" / "train_v5"
CLEAN_DIR = ROOT_DIR / "data" / "clean"
TOKENIZER_PATH = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "base" / "tokenizer.json"


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (text or "").strip()).encode("utf-8")).hexdigest()


def _collect_forbidden() -> Set[str]:
    hashes: Set[str] = set()
    for bp in sorted(BENCH_DIR.glob("*.jsonl")):
        for line in bp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("reference_code", "full_code", "header"):
                if row.get(k):
                    hashes.add(_fp(row[k]))
    forbid_cache = CLEAN_DIR / "evalplus_forbidden_hashes.json"
    if forbid_cache.exists():
        hashes.update(json.loads(forbid_cache.read_text(encoding="utf-8")).get("code_hashes", []))
    return hashes


# 12 disjoint training schemas: (prefix_tag, main_ddl, aux_ddl, main_rows, aux_rows, cat_col, grp_vals, num_col, date_col, status_col, status_vals)
TRAIN_SCHEMAS: List[Dict[str, Any]] = [
    {
        "tag": "retail",
        "tbl": "retail_sales",
        "aux": "retail_stores",
        "cols": ("id INT", "store_id INT", "category TEXT", "revenue REAL", "sale_date TEXT", "channel TEXT"),
        "aux_cols": ("id INT", "store_city TEXT"),
        "cat": "category",
        "cats": ("Audio", "Cables", "Monitors"),
        "num": "revenue",
        "date": "sale_date",
        "stat": "channel",
        "stats": ("online", "pos", "refund"),
        "aux_join": "store_id",
        "aux_label": "store_city",
        "aux_vals": ((1, "Seattle"), (2, "Portland"), (3, "Boise")),
    },
    {
        "tag": "freight",
        "tbl": "freight_shipments",
        "aux": "freight_carriers",
        "cols": ("id INT", "carrier_id INT", "corridor TEXT", "weight_kg REAL", "ship_date TEXT", "mode TEXT"),
        "aux_cols": ("id INT", "carrier_name TEXT"),
        "cat": "corridor",
        "cats": ("West", "Midwest", "South"),
        "num": "weight_kg",
        "date": "ship_date",
        "stat": "mode",
        "stats": ("air", "rail", "hold"),
        "aux_join": "carrier_id",
        "aux_label": "carrier_name",
        "aux_vals": ((1, "Cascade"), (2, "Prairie"), (3, "Coastal")),
    },
    {
        "tag": "factory",
        "tbl": "factory_batches",
        "aux": "factory_lines",
        "cols": ("id INT", "line_id INT", "alloy TEXT", "yield_pct REAL", "run_date TEXT", "shift TEXT"),
        "aux_cols": ("id INT", "plant_code TEXT"),
        "cat": "alloy",
        "cats": ("AL6061", "SS304", "TI64"),
        "num": "yield_pct",
        "date": "run_date",
        "stat": "shift",
        "stats": ("day", "night", "maint"),
        "aux_join": "line_id",
        "aux_label": "plant_code",
        "aux_vals": ((1, "P-North"), (2, "P-East"), (3, "P-West")),
    },
    {
        "tag": "cloud",
        "tbl": "cloud_usage",
        "aux": "cloud_projects",
        "cols": ("id INT", "proj_id INT", "service TEXT", "cost_usd REAL", "usage_day TEXT", "tier TEXT"),
        "aux_cols": ("id INT", "owner_org TEXT"),
        "cat": "service",
        "cats": ("Compute", "Storage", "Net"),
        "num": "cost_usd",
        "date": "usage_day",
        "stat": "tier",
        "stats": ("prod", "dev", "idle"),
        "aux_join": "proj_id",
        "aux_label": "owner_org",
        "aux_vals": ((1, "CoreInfra"), (2, "MLOps"), (3, "DataEng")),
    },
    {
        "tag": "library",
        "tbl": "library_loans",
        "aux": "library_members",
        "cols": ("id INT", "member_id INT", "genre TEXT", "days_held REAL", "loan_date TEXT", "state TEXT"),
        "aux_cols": ("id INT", "branch_name TEXT"),
        "cat": "genre",
        "cats": ("SciFi", "History", "Physics"),
        "num": "days_held",
        "date": "loan_date",
        "stat": "state",
        "stats": ("returned", "active", "overdue"),
        "aux_join": "member_id",
        "aux_label": "branch_name",
        "aux_vals": ((1, "Central"), (2, "Oakridge"), (3, "Harbor")),
    },
    {
        "tag": "fleet",
        "tbl": "fleet_trips",
        "aux": "fleet_depots",
        "cols": ("id INT", "depot_id INT", "route_type TEXT", "distance_km REAL", "trip_date TEXT", "fuel TEXT"),
        "aux_cols": ("id INT", "depot_zone TEXT"),
        "cat": "route_type",
        "cats": ("Urban", "Highway", "Rural"),
        "num": "distance_km",
        "date": "trip_date",
        "stat": "fuel",
        "stats": ("ev", "hybrid", "diesel"),
        "aux_join": "depot_id",
        "aux_label": "depot_zone",
        "aux_vals": ((1, "Zone-A"), (2, "Zone-B"), (3, "Zone-C")),
    },
    {
        "tag": "solar",
        "tbl": "solar_inverters",
        "aux": "solar_farms",
        "cols": ("id INT", "farm_id INT", "array_tag TEXT", "kwh REAL", "log_date TEXT", "op_mode TEXT"),
        "aux_cols": ("id INT", "site_code TEXT"),
        "cat": "array_tag",
        "cats": ("East", "South", "Tracker"),
        "num": "kwh",
        "date": "log_date",
        "stat": "op_mode",
        "stats": ("peak", "curtailed", "fault"),
        "aux_join": "farm_id",
        "aux_label": "site_code",
        "aux_vals": ((1, "Mesa-1"), (2, "Dune-2"), (3, "Ridge-3")),
    },
    {
        "tag": "cafe",
        "tbl": "cafe_orders",
        "aux": "cafe_kiosks",
        "cols": ("id INT", "kiosk_id INT", "drink TEXT", "price REAL", "order_date TEXT", "pay_type TEXT"),
        "aux_cols": ("id INT", "kiosk_loc TEXT"),
        "cat": "drink",
        "cats": ("Espresso", "Matcha", "ColdBrew"),
        "num": "price",
        "date": "order_date",
        "stat": "pay_type",
        "stats": ("card", "app", "cash"),
        "aux_join": "kiosk_id",
        "aux_label": "kiosk_loc",
        "aux_vals": ((1, "Lobby"), (2, "Plaza"), (3, "Station")),
    },
    {
        "tag": "gym",
        "tbl": "gym_checkins",
        "aux": "gym_studios",
        "cols": ("id INT", "studio_id INT", "class_name TEXT", "minutes REAL", "visit_date TEXT", "plan TEXT"),
        "aux_cols": ("id INT", "studio_city TEXT"),
        "cat": "class_name",
        "cats": ("Cycling", "Rowing", "Mobility"),
        "num": "minutes",
        "date": "visit_date",
        "stat": "plan",
        "stats": ("plus", "basic", "trial"),
        "aux_join": "studio_id",
        "aux_label": "studio_city",
        "aux_vals": ((1, "Midtown"), (2, "Uptown"), (3, "Bayside")),
    },
    {
        "tag": "hotel",
        "tbl": "hotel_bookings",
        "aux": "hotel_wings",
        "cols": ("id INT", "wing_id INT", "room_tier TEXT", "rate_usd REAL", "checkin_day TEXT", "booking_src TEXT"),
        "aux_cols": ("id INT", "wing_name TEXT"),
        "cat": "room_tier",
        "cats": ("Suite", "Queen", "King"),
        "num": "rate_usd",
        "date": "checkin_day",
        "stat": "booking_src",
        "stats": ("direct", "ota", "corp"),
        "aux_join": "wing_id",
        "aux_label": "wing_name",
        "aux_vals": ((1, "Tower"), (2, "Garden"), (3, "Atrium")),
    },
    {
        "tag": "podcast",
        "tbl": "podcast_plays",
        "aux": "podcast_shows",
        "cols": ("id INT", "show_id INT", "topic TEXT", "listen_sec REAL", "play_date TEXT", "device TEXT"),
        "aux_cols": ("id INT", "show_title TEXT"),
        "cat": "topic",
        "cats": ("Systems", "Design", "Markets"),
        "num": "listen_sec",
        "date": "play_date",
        "stat": "device",
        "stats": ("mobile", "web", "car"),
        "aux_join": "show_id",
        "aux_label": "show_title",
        "aux_vals": ((1, "Signal"), (2, "Kernel"), (3, "Vector")),
    },
    {
        "tag": "assay",
        "tbl": "lab_assays",
        "aux": "lab_benches",
        "cols": ("id INT", "bench_id INT", "reagent TEXT", "conc_mg REAL", "test_date TEXT", "qc_flag TEXT"),
        "aux_cols": ("id INT", "bench_code TEXT"),
        "cat": "reagent",
        "cats": ("BufferA", "EnzymeB", "SaltC"),
        "num": "conc_mg",
        "date": "test_date",
        "stat": "qc_flag",
        "stats": ("pass", "retest", "hold"),
        "aux_join": "bench_id",
        "aux_label": "bench_code",
        "aux_vals": ((1, "Lab-01"), (2, "Lab-02"), (3, "Lab-03")),
    },
]


def _setup_for_schema(sc: Dict[str, Any]) -> Tuple[List[str], str]:
    tbl_ddl = f"CREATE TABLE {sc['tbl']}({', '.join(sc['cols'])});"
    aux_ddl = f"CREATE TABLE {sc['aux']}({', '.join(sc['aux_cols'])});"
    inserts: List[str] = []
    # Leave aux id=2 empty on some queries? Insert ids 1 and 3 in main so id=2 tests LEFT JOIN 0 / anti-join!
    for aid, albl in sc["aux_vals"]:
        inserts.append(f"INSERT INTO {sc['aux']} VALUES ({aid}, '{albl}');")
    dates = ("2026-01-05", "2026-01-18", "2026-02-04", "2026-02-19", "2026-03-07")
    rid = 0
    for cat in sc["cats"]:
        for idx in range(3):
            rid += 1
            fk = 1 if (rid % 2 == 1) else 3
            val = round(10.0 + rid * 4.5 + idx * 2.0, 2)
            dt = dates[(rid + idx) % len(dates)]
            st = sc["stats"][(rid + idx) % len(sc["stats"])]
            inserts.append(f"INSERT INTO {sc['tbl']} VALUES ({rid}, {fk}, '{cat}', {val}, '{dt}', '{st}');")
    return [aux_ddl, tbl_ddl] + inserts, f"-- {aux_ddl}\n-- {tbl_ddl}"


def build_sql_analytics(tok: Tokenizer, forbidden: Set[str], target_rows: int = 2400) -> Dict[str, Any]:
    rng = random.Random(2028)
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    setup_cache = {sc["tag"]: _setup_for_schema(sc) for sc in TRAIN_SCHEMAS}

    candidates: List[Tuple[str, str, str, List[str]]] = []
    # Deterministically synthesize 2,400+ distinct live-verified analytical SQL queries across 12 schemas x 10 families
    for rep in range(36):
        for sc in TRAIN_SCHEMAS:
            setup_sql, ddl_hdr = setup_cache[sc["tag"]]
            t, aux = sc["tbl"], sc["aux"]
            cat, num, dt, st = sc["cat"], sc["num"], sc["date"], sc["stat"]
            s0, s1, s2 = sc["stats"]
            st_pair = ((s0, s1), (s1, s2), (s0, s2))[rep % 3]
            c0 = sc["cats"][rep % len(sc["cats"])]
            order_dir = "DESC" if rep % 2 == 0 else "ASC"
            agg_fn, agg_alias = (
                ("SUM", "total_val"),
                ("AVG", "avg_val"),
                ("MAX", "max_val"),
                ("MIN", "min_val"),
                ("COUNT", "row_cnt"),
            )[rep % 5]
            min_cnt = 1 + (rep % 2)
            thr_num = (0.0, 12.0, 18.0, 22.0)[rep % 4]
            grp_col = cat if (rep // 3) % 2 == 0 else st
            lim_clause = f" LIMIT {3 + (rep % 4)}" if (rep // 6) % 2 == 1 else ""
            verb = ("Return", "Compute", "Query", "List")[rep % 4]
            has_thr = (rep % 2 == 1)
            where_thr_prompt = f" where {num} > {thr_num}" if has_thr else ""
            where_thr_sql = f" WHERE {num} > {thr_num}" if has_thr else ""

            # 1. Filtered GROUP BY + HAVING (natural-language keeping groups AND explicit HAVING)
            if rep % 2 == 0:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-GRP-{rep}",
                    ddl_hdr,
                    f"For {st} = '{st_pair[0]}', {verb.lower()} {grp_col} and COUNT(*) AS err_cnt grouped by {grp_col} keeping groups with COUNT(*) >= {min_cnt} ordered by {grp_col} {order_dir}{lim_clause}.",
                    f"SELECT {grp_col}, COUNT(*) AS err_cnt FROM {t} WHERE {st} = '{st_pair[0]}' GROUP BY {grp_col} HAVING COUNT(*) >= {min_cnt} ORDER BY {grp_col} {order_dir}{lim_clause};",
                ))
            else:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-GRP-{rep}",
                    ddl_hdr,
                    f"{verb} {grp_col} and {agg_fn}({num}) AS {agg_alias} where {st} != '{st_pair[1]}' and {num} > {thr_num} keeping HAVING COUNT(*) >= {min_cnt} ordered by {grp_col} {order_dir}{lim_clause}.",
                    f"SELECT {grp_col}, {agg_fn}({num}) AS {agg_alias} FROM {t} WHERE {st} != '{st_pair[1]}' AND {num} > {thr_num} GROUP BY {grp_col} HAVING COUNT(*) >= {min_cnt} ORDER BY {grp_col} {order_dir}{lim_clause};",
                ))

            # 2. LEFT JOIN + COALESCE with varied aggregates & ordering (only filter in ON if stated in prompt)
            join_agg = ("SUM", "AVG", "MAX", "COUNT")[rep % 4]
            on_thr_sql = f" AND m.{num} > {thr_num}" if has_thr else ""
            candidates.append((
                f"SQL-TRN-{sc['tag']}-LJOIN-{rep}",
                ddl_hdr,
                f"{verb} {aux}.{sc['aux_label']} and COALESCE({join_agg}({t}.{num}), 0) AS joined_{agg_alias} via LEFT JOIN{where_thr_prompt} ordered by {aux}.{sc['aux_label']} {order_dir}{lim_clause}.",
                f"SELECT a.{sc['aux_label']}, COALESCE({join_agg}(m.{num}), 0) AS joined_{agg_alias} FROM {aux} a LEFT JOIN {t} m ON a.id = m.{sc['aux_join']}{on_thr_sql} GROUP BY a.id, a.{sc['aux_label']} ORDER BY a.{sc['aux_label']} {order_dir}{lim_clause};",
            ))

            # 2b. Inner JOIN + GROUP BY (aliased and unaliased forms)
            if rep % 2 == 0:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-IJOIN-{rep}",
                    ddl_hdr,
                    f"{verb} {sc['aux_label']} and {join_agg}({t}.{num}) AS total_{num} via JOIN grouped by {sc['aux_label']} ordered by {sc['aux_label']} {order_dir}{lim_clause}.",
                    f"SELECT a.{sc['aux_label']}, {join_agg}(m.{num}) AS total_{num} FROM {aux} a JOIN {t} m ON a.id = m.{sc['aux_join']} GROUP BY a.{sc['aux_label']} ORDER BY a.{sc['aux_label']} {order_dir}{lim_clause};",
                ))
            else:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-IJOIN-{rep}",
                    ddl_hdr,
                    f"{verb} {aux}.{sc['aux_label']} and {join_agg}({t}.{num}) AS joined_{agg_alias} using INNER JOIN grouped by {aux}.{sc['aux_label']} ordered by {aux}.{sc['aux_label']} {order_dir}{lim_clause}.",
                    f"SELECT {aux}.{sc['aux_label']}, {join_agg}({t}.{num}) AS joined_{agg_alias} FROM {aux} INNER JOIN {t} ON {aux}.id = {t}.{sc['aux_join']} GROUP BY {aux}.{sc['aux_label']} ORDER BY {aux}.{sc['aux_label']} {order_dir}{lim_clause};",
                ))

            # 3. ROW_NUMBER / RANK / DENSE_RANK top-k per partition CTE
            rk_fn = ("ROW_NUMBER", "RANK", "DENSE_RANK")[rep % 3]
            top_k = 1 + (rep % 2)
            part_col = cat if (rep % 4) < 2 else st
            candidates.append((
                f"SQL-TRN-{sc['tag']}-TOPN-{rep}",
                ddl_hdr,
                f"Using a CTE with {rk_fn}() OVER (PARTITION BY {part_col} ORDER BY {num} {order_dir}, id ASC) AS rn, {verb.lower()} {part_col}, id, {num}{where_thr_prompt} where rn <= {top_k} ordered by {part_col} ASC, id ASC.",
                f"WITH ranked AS (SELECT {part_col}, id, {num}, {rk_fn}() OVER (PARTITION BY {part_col} ORDER BY {num} {order_dir}, id ASC) AS rn FROM {t}{where_thr_sql}) SELECT {part_col}, id, {num} FROM ranked WHERE rn <= {top_k} ORDER BY {part_col} ASC, id ASC;",
            ))

            # 4. Running cumulative window sum/avg/max/min (unpartitioned on even reps, partitioned on odd reps, no silent WHERE)
            win_op, win_alias = (("SUM", "running_sum"), ("AVG", "running_avg"), ("MAX", "running_max"), ("MIN", "running_min"))[rep % 4]
            if rep % 2 == 0:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-WIN-{rep}",
                    ddl_hdr,
                    f"{verb} id and running cumulative {win_op}({num}) OVER (ORDER BY {dt}, id) AS running_total ordered by id {order_dir}{lim_clause}.",
                    f"SELECT id, {win_op}({num}) OVER (ORDER BY {dt}, id) AS running_total FROM {t} ORDER BY id {order_dir}{lim_clause};",
                ))
            else:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-WIN-{rep}",
                    ddl_hdr,
                    f"{verb} id, {part_col}, and {win_op}({num}) OVER (PARTITION BY {part_col} ORDER BY {dt}, id) AS {win_alias}_{rep % 3} ordered by id {order_dir}{lim_clause}.",
                    f"SELECT id, {part_col}, {win_op}({num}) OVER (PARTITION BY {part_col} ORDER BY {dt}, id) AS {win_alias}_{rep % 3} FROM {t} ORDER BY id {order_dir}{lim_clause};",
                ))

            # 5. LAG/LEAD step difference
            lag_op = "LAG" if rep % 2 == 0 else "LEAD"
            lag_off = 1 + (rep % 2)
            candidates.append((
                f"SQL-TRN-{sc['tag']}-LAG-{rep}",
                ddl_hdr,
                f"{verb} id, {part_col}, and {num} - {lag_op}({num}, {lag_off}) OVER (PARTITION BY {part_col} ORDER BY id {order_dir}) AS diff_val ordered by id {order_dir}{lim_clause}.",
                f"SELECT id, {part_col}, {num} - {lag_op}({num}, {lag_off}) OVER (PARTITION BY {part_col} ORDER BY id {order_dir}) AS diff_val FROM {t} ORDER BY id {order_dir}{lim_clause};",
            ))

            # 6. CASE WHEN conditional pivot (counts vs metric sums)
            if rep % 3 == 0:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-CASE-{rep}",
                    ddl_hdr,
                    f"{verb} {cat}, SUM(CASE WHEN {st}='{st_pair[0]}' THEN 1 ELSE 0 END) AS cnt_a, SUM(CASE WHEN {st}='{st_pair[1]}' THEN 1 ELSE 0 END) AS cnt_b{where_thr_prompt} ordered by {cat} {order_dir}{lim_clause}.",
                    f"SELECT {cat}, SUM(CASE WHEN {st} = '{st_pair[0]}' THEN 1 ELSE 0 END) AS cnt_a, SUM(CASE WHEN {st} = '{st_pair[1]}' THEN 1 ELSE 0 END) AS cnt_b FROM {t}{where_thr_sql} GROUP BY {cat} ORDER BY {cat} {order_dir}{lim_clause};",
                ))
            else:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-CASE-{rep}",
                    ddl_hdr,
                    f"{verb} {cat}, SUM(CASE WHEN {st}='{st_pair[0]}' THEN {num} ELSE 0 END) AS sum_a, SUM(CASE WHEN {st}='{st_pair[1]}' THEN {num} ELSE 0 END) AS sum_b{where_thr_prompt} ordered by {cat} {order_dir}.",
                    f"SELECT {cat}, SUM(CASE WHEN {st} = '{st_pair[0]}' THEN {num} ELSE 0 END) AS sum_a, SUM(CASE WHEN {st} = '{st_pair[1]}' THEN {num} ELSE 0 END) AS sum_b FROM {t}{where_thr_sql} GROUP BY {cat} ORDER BY {cat} {order_dir};",
                ))

            # 7. Share of total / partition share %
            ndigits = 1 + (rep % 3)
            over_part = "" if rep % 2 == 0 else f"PARTITION BY {cat}"
            lim_sh = f" LIMIT {3 + (rep % 4)}"
            candidates.append((
                f"SQL-TRN-{sc['tag']}-SHARE-{rep}",
                ddl_hdr,
                f"{verb} id, {cat}, and ROUND(100.0 * {num} / SUM({num}) OVER ({over_part}), {ndigits}) AS pct_share{where_thr_prompt} ordered by id {order_dir}{lim_sh}.",
                f"SELECT id, {cat}, ROUND(100.0 * {num} / SUM({num}) OVER ({over_part}), {ndigits}) AS pct_share FROM {t}{where_thr_sql} ORDER BY id {order_dir}{lim_sh};",
            ))

            # 8. Monthly SUBSTR rollup
            candidates.append((
                f"SQL-TRN-{sc['tag']}-MONTH-{rep}",
                ddl_hdr,
                f"{verb} monthly SUBSTR({dt}, 1, 7) AS ym and {agg_fn}({num}) AS m_val where {cat} = '{c0}' and {num} > {thr_num} grouped by ym ordered by ym {order_dir}.",
                f"SELECT SUBSTR({dt}, 1, 7) AS ym, {agg_fn}({num}) AS m_val FROM {t} WHERE {cat} = '{c0}' AND {num} > {thr_num} GROUP BY ym ORDER BY ym {order_dir};",
            ))

            # 9. Anti-join IS NULL (unfiltered LEFT JOIN on even reps, filtered LEFT JOIN on odd reps)
            if rep % 2 == 0:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-ANTI-{rep}",
                    ddl_hdr,
                    f"{verb} {aux}.{sc['aux_label']} for rows with zero matches in {t} using LEFT JOIN and IS NULL ordered by {aux}.{sc['aux_label']} {order_dir}.",
                    f"SELECT a.{sc['aux_label']} FROM {aux} a LEFT JOIN {t} m ON a.id = m.{sc['aux_join']} WHERE m.{sc['aux_join']} IS NULL ORDER BY a.{sc['aux_label']} {order_dir};",
                ))
            else:
                candidates.append((
                    f"SQL-TRN-{sc['tag']}-ANTI-{rep}",
                    ddl_hdr,
                    f"{verb} {aux}.{sc['aux_label']} having no matching rows in {t} for {cat} = '{c0}' using LEFT JOIN and IS NULL ordered by {aux}.{sc['aux_label']} {order_dir}.",
                    f"SELECT a.{sc['aux_label']} FROM {aux} a LEFT JOIN {t} m ON a.id = m.{sc['aux_join']} AND m.{cat} = '{c0}' WHERE m.{sc['aux_join']} IS NULL ORDER BY a.{sc['aux_label']} {order_dir};",
                ))

            # 10. Scalar subquery comparison against AVG / MIN / MAX
            cmp_op = (">", "<", ">=")[rep % 3]
            sub_fn = ("AVG", "MIN")[rep % 2]
            candidates.append((
                f"SQL-TRN-{sc['tag']}-SUBQ-{rep}",
                ddl_hdr,
                f"{verb} id, {cat}, {num} where {num} {cmp_op} (SELECT {sub_fn}({num}) FROM {t} WHERE {st} != '{st_pair[1]}') ordered by id {order_dir}{lim_clause}.",
                f"SELECT id, {cat}, {num} FROM {t} WHERE {num} {cmp_op} (SELECT {sub_fn}({num}) FROM {t} WHERE {st} != '{st_pair[1]}') ORDER BY id {order_dir}{lim_clause};",
            ))

    rng.shuffle(candidates)
    verified_count = 0
    for cid, ddl_hdr, prompt_desc, sql_body in candidates:
        if len(rows) >= target_rows:
            break
        tag = cid.split("-")[2]
        setup_sql, _ = setup_cache[tag]
        hdr = f"-- SQLite Schema:\n{ddl_hdr}\n-- Task: {prompt_desc}\n-- SQLite Query:"
        full_code = f"{hdr}\n{sql_body}"
        fp = _fp(full_code)
        if fp in seen or fp in forbidden or _fp(hdr) in forbidden:
            continue
        if len(tok.encode(full_code).ids) + 1 > 512:
            continue
        # Live SQLite verification on training setup DDL (verify query executes cleanly and check syntax/read-only)
        res = verify_sql_candidate(full_code, unit_tests=None)
        # Re-run against full populated setup_sql to guarantee valid join/column names too!
        import sqlite3
        conn = sqlite3.connect(":memory:")
        try:
            for stmt in setup_sql:
                conn.executescript(stmt)
            actual = conn.execute(sql_body).fetchall()
        except sqlite3.Error:
            conn.close()
            continue
        conn.close()
        if not (res.ast_valid and res.tests_passed) or not actual:
            continue
        seen.add(fp)
        verified_count += 1
        rows.append(
            {
                "id": cid,
                "domain": "sql_analytics",
                "header": hdr,
                "full_code": full_code,
                "unit_tests": [],
            }
        )

    out_path = TRAIN_DIR / "pool_a_sql_analytics.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = {"out_path": str(out_path), "rows": len(rows), "verified_live_sqlite": verified_count}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    build_sql_analytics(tok, _collect_forbidden(), target_rows=2400)
