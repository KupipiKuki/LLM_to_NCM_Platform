"""
Builds the Expanded 100-Task / 10-Domain Specialist Benchmark (`benchmarks/eval_specialists_v25.jsonl`):
  - Loads all 48 existing verified tasks from `benchmarks/eval_domains_pool_a_b.jsonl` (8 domains x 6 tasks)
  - Adds 4 brand-new verified tasks to each of those 8 domains (+32 tasks -> 10 per domain)
  - Adds 10 verified `algo_competitive` tasks (`ALGO-001`..`ALGO-010`)
  - Adds 10 verified `sql_analytics` tasks (`SQL-001`..`SQL-010`) with live SQLite `:memory:` JSON test specs
Asserts 100/100 exact `NCMInferenceEngine.route_expert` match and 100% reference-solution pass rate via `run_domain_verifier`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.verifiers import run_domain_verifier


ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_EVAL_PATH = ROOT_DIR / "benchmarks" / "eval_domains_pool_a_b.jsonl"
OUT_EVAL_PATH = ROOT_DIR / "benchmarks" / "eval_specialists_v25.jsonl"

ALL_EXPERTS = {
    "core",
    "algo_competitive",
    "data",
    "scimath",
    "grid",
    "godot_4_7",
    "web_ui",
    "web_js",
    "java_core",
    "matlab_sim",
    "logic_reasoner",
    "math_pot",
    "stem_mcq_cot",
    "sql_analytics",
}


def _sql_task(
    tid: str,
    setup_sql: List[str],
    prompt_task: str,
    ref_query: str,
    expected_rows: List[List[Any]],
    order_sensitive: bool = True,
) -> Tuple[Dict[str, Any], str]:
    ddl_comments = "\n".join(f"-- {s}" for s in setup_sql if s.strip().upper().startswith("CREATE TABLE"))
    hdr = f"-- SQLite Schema:\n{ddl_comments}\n-- Task: {prompt_task}\n-- SQLite Query:"
    spec = json.dumps(
        {
            "setup_sql": setup_sql,
            "expected_rows": expected_rows,
            "order_sensitive": order_sensitive,
            "float_tol": 1e-4,
        }
    )
    rec = {"id": tid, "domain": "sql_analytics", "header": hdr, "unit_tests": [spec]}
    return rec, hdr + "\n" + ref_query


def _new_tasks_and_refs() -> List[Tuple[Dict[str, Any], str]]:
    items: List[Tuple[Dict[str, Any], str]] = []

    # ---- 4 new DATA tasks (DATA-007..010) ----
    items.append((
        {
            "id": "DATA-007",
            "domain": "data",
            "header": "def median_by_category(records: list[dict], cat_col: str, val_col: str) -> dict:\n    \"\"\"Return dict mapping each cat_col to the median of val_col as float using pandas groupby.\"\"\"",
            "unit_tests": ["import pandas as pd; out = median_by_category([{'c': 'x', 'v': 1}, {'c': 'x', 'v': 9}, {'c': 'x', 'v': 3}, {'c': 'y', 'v': 4}], 'c', 'v'); assert abs(out['x'] - 3.0) < 1e-6 and abs(out['y'] - 4.0) < 1e-6"],
        },
        "def median_by_category(records: list[dict], cat_col: str, val_col: str) -> dict:\n    import pandas as pd\n    if not records:\n        return {}\n    s = pd.DataFrame(records).groupby(cat_col)[val_col].median()\n    return {k: float(v) for k, v in s.to_dict().items()}",
    ))
    items.append((
        {
            "id": "DATA-008",
            "domain": "data",
            "header": "def inner_join_records(left_rows: list[dict], right_rows: list[dict], key: str) -> list[dict]:\n    \"\"\"Inner-join two lists of row dicts on key column using pandas merge and return list[dict].\"\"\"",
            "unit_tests": ["out = inner_join_records([{'id': 1, 'a': 10}, {'id': 2, 'a': 20}], [{'id': 2, 'b': 99}], 'id'); assert out == [{'id': 2, 'a': 20, 'b': 99}]"],
        },
        "def inner_join_records(left_rows: list[dict], right_rows: list[dict], key: str) -> list[dict]:\n    import pandas as pd\n    if not left_rows or not right_rows:\n        return []\n    return pd.merge(pd.DataFrame(left_rows), pd.DataFrame(right_rows), on=key, how='inner').to_dict(orient='records')",
    ))
    items.append((
        {
            "id": "DATA-009",
            "domain": "data",
            "header": "def value_share_map(values: list[str]) -> dict:\n    \"\"\"Compute normalized frequency share (sum=1.0) of each string using pandas Series value_counts(normalize=True).\"\"\"",
            "unit_tests": ["out = value_share_map(['a', 'a', 'b', 'c']); assert abs(out['a'] - 0.5) < 1e-6 and abs(out['b'] - 0.25) < 1e-6"],
        },
        "def value_share_map(values: list[str]) -> dict:\n    import pandas as pd\n    if not values:\n        return {}\n    vc = pd.Series(values).value_counts(normalize=True)\n    return {str(k): float(v) for k, v in vc.to_dict().items()}",
    ))
    items.append((
        {
            "id": "DATA-010",
            "domain": "data",
            "header": "def cummax_series(values: list[float]) -> list[float]:\n    \"\"\"Return cumulative maximum of values as list[float] using pandas Series.cummax().\"\"\"",
            "unit_tests": ["assert cummax_series([3.0, 1.0, 5.0, 2.0]) == [3.0, 3.0, 5.0, 5.0]"],
        },
        "def cummax_series(values: list[float]) -> list[float]:\n    import pandas as pd\n    if not values:\n        return []\n    return [float(v) for v in pd.Series(values, dtype=float).cummax().tolist()]",
    ))

    # ---- 4 new SCIMATH tasks (SCIMATH-007..010) ----
    items.append((
        {
            "id": "SCIMATH-007",
            "domain": "scimath",
            "header": "def cosine_similarity_vec(a: list[float], b: list[float]) -> float:\n    \"\"\"Return cosine similarity between vectors a and b using numpy; return 0.0 if either norm is 0.\"\"\"",
            "unit_tests": ["assert abs(cosine_similarity_vec([1.0, 0.0], [1.0, 1.0]) - 0.70710678) < 1e-5 and cosine_similarity_vec([0.0, 0.0], [1.0, 2.0]) == 0.0"],
        },
        "def cosine_similarity_vec(a: list[float], b: list[float]) -> float:\n    import numpy as np\n    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)\n    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))\n    return 0.0 if denom == 0.0 else float(np.dot(va, vb) / denom)",
    ))
    items.append((
        {
            "id": "SCIMATH-008",
            "domain": "scimath",
            "header": "def solve_2x2_linalg(mat: list[list[float]], rhs: list[float]) -> list[float]:\n    \"\"\"Solve linear system mat @ x = rhs using numpy.linalg.solve and return list[float].\"\"\"",
            "unit_tests": ["out = solve_2x2_linalg([[2.0, 1.0], [1.0, 3.0]], [5.0, 5.0]); assert abs(out[0] - 2.0) < 1e-6 and abs(out[1] - 1.0) < 1e-6"],
        },
        "def solve_2x2_linalg(mat: list[list[float]], rhs: list[float]) -> list[float]:\n    import numpy as np\n    return [float(v) for v in np.linalg.solve(np.asarray(mat, dtype=float), np.asarray(rhs, dtype=float)).tolist()]",
    ))
    items.append((
        {
            "id": "SCIMATH-009",
            "domain": "scimath",
            "header": "def eval_poly_np(coeffs: list[float], x: float) -> float:\n    \"\"\"Evaluate polynomial with descending coefficients using np.polyval(coeffs, x) and return float.\"\"\"",
            "unit_tests": ["assert abs(eval_poly_np([2.0, -3.0, 1.0], 3.0) - 10.0) < 1e-6"],
        },
        "def eval_poly_np(coeffs: list[float], x: float) -> float:\n    import numpy as np\n    return float(np.polyval(coeffs, x))",
    ))
    items.append((
        {
            "id": "SCIMATH-010",
            "domain": "scimath",
            "header": "def weighted_euclidean_dist(u: list[float], v: list[float], w: list[float]) -> float:\n    \"\"\"Compute weighted Euclidean distance sqrt(sum(w * (u - v)^2)) using numpy.\"\"\"",
            "unit_tests": ["assert abs(weighted_euclidean_dist([1.0, 2.0], [4.0, 6.0], [1.0, 1.0]) - 5.0) < 1e-6"],
        },
        "def weighted_euclidean_dist(u: list[float], v: list[float], w: list[float]) -> float:\n    import numpy as np\n    duv = np.asarray(u, dtype=float) - np.asarray(v, dtype=float)\n    return float(np.sqrt(np.sum(np.asarray(w, dtype=float) * (duv ** 2))))",
    ))

    # ---- 4 new GRID tasks (GRID-007..010) ----
    items.append((
        {
            "id": "GRID-007",
            "domain": "grid",
            "header": "def apparent_power_mva(p_mw: float, q_mvar: float) -> float:\n    \"\"\"Compute apparent power S = sqrt(P^2 + Q^2) in MVA.\"\"\"",
            "unit_tests": ["assert abs(apparent_power_mva(30.0, 40.0) - 50.0) < 1e-6"],
        },
        "def apparent_power_mva(p_mw: float, q_mvar: float) -> float:\n    import math\n    return float(math.hypot(p_mw, q_mvar))",
    ))
    items.append((
        {
            "id": "GRID-008",
            "domain": "grid",
            "header": "def voltage_deviation_pu(v_actual_kv: float, v_base_kv: float) -> float:\n    \"\"\"Return absolute per-unit voltage deviation |v_actual_kv / v_base_kv - 1.0|.\"\"\"",
            "unit_tests": ["assert abs(voltage_deviation_pu(12.42, 13.8) - 0.1) < 1e-6"],
        },
        "def voltage_deviation_pu(v_actual_kv: float, v_base_kv: float) -> float:\n    return abs((v_actual_kv / v_base_kv) - 1.0)",
    ))
    items.append((
        {
            "id": "GRID-009",
            "domain": "grid",
            "header": "def reactive_shunt_mvar(v_pu: float, b_mvar_rated: float) -> float:\n    \"\"\"Return shunt reactive power injection Q_mvar = (v_pu ** 2) * b_mvar_rated.\"\"\"",
            "unit_tests": ["assert abs(reactive_shunt_mvar(1.05, 20.0) - 22.05) < 1e-6"],
        },
        "def reactive_shunt_mvar(v_pu: float, b_mvar_rated: float) -> float:\n    return float((v_pu ** 2) * b_mvar_rated)",
    ))
    items.append((
        {
            "id": "GRID-010",
            "domain": "grid",
            "header": "def dc_line_flow_mw(theta_i_rad: float, theta_j_rad: float, x_pu: float, base_mva: float = 100.0) -> float:\n    \"\"\"Compute DC power-flow MW transfer P_ij = base_mva * (theta_i_rad - theta_j_rad) / x_pu.\"\"\"",
            "unit_tests": ["assert abs(dc_line_flow_mw(0.2, 0.05, 0.1, 100.0) - 150.0) < 1e-6"],
        },
        "def dc_line_flow_mw(theta_i_rad: float, theta_j_rad: float, x_pu: float, base_mva: float = 100.0) -> float:\n    return float(base_mva * (theta_i_rad - theta_j_rad) / x_pu)",
    ))

    # ---- 4 new GODOT 4.7 tasks (GODOT-007..010) ----
    items.append((
        {"id": "GODOT-007", "domain": "godot_4_7", "header": "# Smoothly interpolates float cur toward target step by delta_val.\nfunc move_scalar(cur: float, target: float, step: float) -> float:"},
        "# Smoothly interpolates float cur toward target step by delta_val.\nfunc move_scalar(cur: float, target: float, step: float) -> float:\n\treturn move_toward(cur, target, step)",
    ))
    items.append((
        {"id": "GODOT-008", "domain": "godot_4_7", "header": "# Applies gravity to CharacterBody2D vertical velocity.\nfunc apply_gravity(vel: Vector2, grav: float, delta: float) -> Vector2:"},
        "# Applies gravity to CharacterBody2D vertical velocity.\nfunc apply_gravity(vel: Vector2, grav: float, delta: float) -> Vector2:\n\tvel.y += grav * delta\n\treturn vel",
    ))
    items.append((
        {"id": "GODOT-009", "domain": "godot_4_7", "header": "# Computes normalized direction from src to dst Vector2.\nfunc dir_to(src: Vector2, dst: Vector2) -> Vector2:"},
        "# Computes normalized direction from src to dst Vector2.\nfunc dir_to(src: Vector2, dst: Vector2) -> Vector2:\n\treturn (dst - src).normalized()",
    ))
    items.append((
        {"id": "GODOT-010", "domain": "godot_4_7", "header": "# Clamps Node2D health value within [0, max_hp].\nfunc clamp_hp(hp: int, max_hp: int) -> int:"},
        "# Clamps Node2D health value within [0, max_hp].\nfunc clamp_hp(hp: int, max_hp: int) -> int:\n\treturn clampi(hp, 0, max_hp)",
    ))

    # ---- 4 new WEB UI tasks (WEB-UI-007..010) ----
    items.append((
        {"id": "WEB-UI-007", "domain": "web_ui", "header": '<!-- Component: Alert Banner -->\n<div class="alert-banner">', "required_selectors": [".alert-banner"]},
        '<!-- Component: Alert Banner -->\n<div class="alert-banner" role="alert"><span class="alert-msg">Notice</span></div>',
    ))
    items.append((
        {"id": "WEB-UI-008", "domain": "web_ui", "header": '<!-- Component: Tag Filter Bar -->\n<nav class="tag-bar">', "required_selectors": [".tag-bar"]},
        '<!-- Component: Tag Filter Bar -->\n<nav class="tag-bar" aria-label="Filters"><button type="button">All</button></nav>',
    ))
    items.append((
        {"id": "WEB-UI-009", "domain": "web_ui", "header": '<!-- Component: Progress Summary Tile -->\n<article class="progress-tile">', "required_selectors": [".progress-tile"]},
        '<!-- Component: Progress Summary Tile -->\n<article class="progress-tile"><h3>Progress</h3><progress value="75" max="100"></progress></article>',
    ))
    items.append((
        {"id": "WEB-UI-010", "domain": "web_ui", "header": '<!-- Component: Compact Toolbar -->\n<header class="compact-toolbar">', "required_selectors": [".compact-toolbar"]},
        '<!-- Component: Compact Toolbar -->\n<header class="compact-toolbar"><strong>Dashboard</strong></header>',
    ))

    # ---- 4 new WEB JS tasks (WEB-JS-007..010) ----
    items.append((
        {
            "id": "WEB-JS-007",
            "domain": "web_js",
            "header": "/** Returns unique sorted numbers ascending. */\nfunction uniqueSorted(nums) {",
            "unit_tests": ["assert.deepStrictEqual(uniqueSorted([3, 1, 2, 1, 3]), [1, 2, 3]);"],
        },
        "function uniqueSorted(nums) {\n  return Array.from(new Set(nums)).sort((a, b) => a - b);\n}",
    ))
    items.append((
        {
            "id": "WEB-JS-008",
            "domain": "web_js",
            "header": "/** Computes arithmetic mean of numeric array or 0 if empty. */\nfunction meanArray(arr) {",
            "unit_tests": ["assert.strictEqual(meanArray([2, 4, 6]), 4);", "assert.strictEqual(meanArray([]), 0);"],
        },
        "function meanArray(arr) {\n  if (!arr.length) return 0;\n  return arr.reduce((s, x) => s + x, 0) / arr.length;\n}",
    ))
    items.append((
        {
            "id": "WEB-JS-009",
            "domain": "web_js",
            "header": "/** Formats cents integer as USD string like '$12.05'. */\nfunction formatCents(cents) {",
            "unit_tests": ["assert.strictEqual(formatCents(1205), '$12.05');", "assert.strictEqual(formatCents(5), '$0.05');"],
        },
        "function formatCents(cents) {\n  return '$' + (cents / 100).toFixed(2);\n}",
    ))
    items.append((
        {
            "id": "WEB-JS-010",
            "domain": "web_js",
            "header": "/** Chunks array items into subarrays of length size. */\nfunction chunkArray(items, size) {",
            "unit_tests": ["assert.deepStrictEqual(chunkArray([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);"],
        },
        "function chunkArray(items, size) {\n  const out = [];\n  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size));\n  return out;\n}",
    ))

    # ---- 4 new JAVA_CORE tasks (JAVA-007..010) ----
    items.append((
        {"id": "JAVA-007", "domain": "java_core", "header": "/** Counts even elements in integer array. */\npublic static int countEvens(int[] nums) {"},
        "public static int countEvens(int[] nums) {\n    int c = 0;\n    for (int v : nums) if (v % 2 == 0) c++;\n    return c;\n}",
    ))
    items.append((
        {"id": "JAVA-008", "domain": "java_core", "header": "/** Computes factorial of non-negative n iteratively. */\npublic static long factorial(int n) {"},
        "public static long factorial(int n) {\n    long res = 1;\n    for (int i = 2; i <= n; i++) res *= i;\n    return res;\n}",
    ))
    items.append((
        {"id": "JAVA-009", "domain": "java_core", "header": "/** Returns true when string s is palindrome ignoring case. */\npublic static boolean isPalindromeIgnoreCase(String s) {"},
        "public static boolean isPalindromeIgnoreCase(String s) {\n    String t = s.toLowerCase();\n    int i = 0, j = t.length() - 1;\n    while (i < j) { if (t.charAt(i++) != t.charAt(j--)) return false; }\n    return true;\n}",
    ))
    items.append((
        {"id": "JAVA-010", "domain": "java_core", "header": "/** Finds maximum element index in non-empty int array. */\npublic static int argMax(int[] arr) {"},
        "public static int argMax(int[] arr) {\n    int best = 0;\n    for (int i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;\n    return best;\n}",
    ))

    # ---- 4 new MATLAB_SIM tasks (MAT-007..010) ----
    items.append((
        {"id": "MAT-007", "domain": "matlab_sim", "header": "function y = l2_norm(v)\n% Computes L2 Euclidean norm of vector v."},
        "function y = l2_norm(v)\n% Computes L2 Euclidean norm of vector v.\n    y = sqrt(sum(v .^ 2));\nend",
    ))
    items.append((
        {"id": "MAT-008", "domain": "matlab_sim", "header": "function z = clip_range(x, lo, hi)\n% Clamps array x element-wise into [lo, hi]."},
        "function z = clip_range(x, lo, hi)\n% Clamps array x element-wise into [lo, hi].\n    z = min(max(x, lo), hi);\nend",
    ))
    items.append((
        {"id": "MAT-009", "domain": "matlab_sim", "header": "function y = trapz_step(a, b, h)\n% Single trapezoidal step integral area."},
        "function y = trapz_step(a, b, h)\n% Single trapezoidal step integral area.\n    y = 0.5 * (a + b) * h;\nend",
    ))
    items.append((
        {"id": "MAT-010", "domain": "matlab_sim", "header": "function r = deg_to_rad(deg)\n% Converts degrees to radians."},
        "function r = deg_to_rad(deg)\n% Converts degrees to radians.\n    r = deg * (pi / 180.0);\nend",
    ))

    # ---- 10 ALGO_COMPETITIVE tasks (ALGO-001..010) ----
    algo_specs = [
        (
            "ALGO-001",
            "def knapsack_01(weights: list[int], values: list[int], capacity: int) -> int:\n    \"\"\"Solve 0/1 knapsack dynamic programming problem returning max achievable value.\"\"\"",
            ["assert knapsack_01([2, 3, 4], [4, 5, 6], 5) == 9", "assert knapsack_01([], [], 5) == 0"],
            "def knapsack_01(weights: list[int], values: list[int], capacity: int) -> int:\n    dp = [0] * (capacity + 1)\n    for w, v in zip(weights, values):\n        for c in range(capacity, w - 1, -1):\n            dp[c] = max(dp[c], dp[c - w] + v)\n    return dp[capacity]",
        ),
        (
            "ALGO-002",
            "def dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:\n    \"\"\"Run Dijkstra shortest_path from src on directed weighted edges (u, v, w); use -1 if unreachable.\"\"\"",
            ["assert dijkstra_shortest_paths(4, [(0, 1, 2), (1, 2, 3), (0, 2, 10)], 0) == [0, 2, 5, -1]"],
            "def dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:\n    import heapq\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges:\n        adj[u].append((v, w))\n    dist = [10**18] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n        for v, w in adj[u]:\n            if d + w < dist[v]:\n                dist[v] = d + w\n                heapq.heappush(pq, (dist[v], v))\n    return [x if x < 10**18 else -1 for x in dist]",
        ),
        (
            "ALGO-003",
            "def topological_order(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    \"\"\"Compute deterministic topological sort (smallest node id first on ties); return [] if cycle exists.\"\"\"",
            ["assert topological_order(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [0, 1, 2, 3]", "assert topological_order(2, [(0, 1), (1, 0)]) == []"],
            "def topological_order(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    import heapq\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    pq = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(pq)\n    order = []\n    while pq:\n        u = heapq.heappop(pq)\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                heapq.heappush(pq, v)\n    return order if len(order) == n else []",
        ),
        (
            "ALGO-004",
            "def edit_distance_dp(a: str, b: str) -> int:\n    \"\"\"Compute Levenshtein edit_distance between strings a and b via dynamic programming.\"\"\"",
            ["assert edit_distance_dp('kitten', 'sitting') == 3", "assert edit_distance_dp('', 'abc') == 3"],
            "def edit_distance_dp(a: str, b: str) -> int:\n    dp = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        ndp = [i]\n        for j, cb in enumerate(b, 1):\n            ndp.append(dp[j - 1] if ca == cb else 1 + min(dp[j], ndp[-1], dp[j - 1]))\n        dp = ndp\n    return dp[-1]",
        ),
        (
            "ALGO-005",
            "def longest_increasing_subsequence(nums: list[int]) -> int:\n    \"\"\"Return length of longest strictly increasing subsequence using binary search patience sorting.\"\"\"",
            ["assert longest_increasing_subsequence([10, 9, 2, 5, 3, 7, 101, 18]) == 4", "assert longest_increasing_subsequence([]) == 0"],
            "def longest_increasing_subsequence(nums: list[int]) -> int:\n    import bisect\n    tails = []\n    for x in nums:\n        idx = bisect.bisect_left(tails, x)\n        if idx == len(tails): tails.append(x)\n        else: tails[idx] = x\n    return len(tails)",
        ),
        (
            "ALGO-006",
            "def sliding_window_max(nums: list[int], k: int) -> list[int]:\n    \"\"\"Compute sliding window maximum over window k using monotonic deque in O(n).\"\"\"",
            ["assert sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]"],
            "def sliding_window_max(nums: list[int], k: int) -> list[int]:\n    from collections import deque\n    dq, out = deque(), []\n    for i, v in enumerate(nums):\n        while dq and dq[0] <= i - k: dq.popleft()\n        while dq and nums[dq[-1]] <= v: dq.pop()\n        dq.append(i)\n        if i >= k - 1: out.append(nums[dq[0]])\n    return out",
        ),
        (
            "ALGO-007",
            "def binary_search_first_ge(nums: list[int], target: int) -> int:\n    \"\"\"Perform binary_search for first index i where nums[i] >= target; return len(nums) if all smaller.\"\"\"",
            ["assert binary_search_first_ge([1, 2, 4, 4, 7], 4) == 2", "assert binary_search_first_ge([1, 3], 9) == 2"],
            "def binary_search_first_ge(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target: lo = mid + 1\n        else: hi = mid\n    return lo",
        ),
        (
            "ALGO-008",
            "def union_find_components(n: int, edges: list[tuple[int, int]]) -> int:\n    \"\"\"Count connected components in undirected graph of n nodes using union_find.\"\"\"",
            ["assert union_find_components(5, [(0, 1), (1, 2), (3, 4)]) == 2", "assert union_find_components(3, []) == 3"],
            "def union_find_components(n: int, edges: list[tuple[int, int]]) -> int:\n    p = list(range(n))\n    def find(x):\n        while p[x] != x:\n            p[x] = p[p[x]]\n            x = p[x]\n        return x\n    comp = n\n    for u, v in edges:\n        ru, rv = find(u), find(v)\n        if ru != rv:\n            p[ru] = rv\n            comp -= 1\n    return comp",
        ),
        (
            "ALGO-009",
            "def coin_change_min_dp(coins: list[int], amount: int) -> int:\n    \"\"\"Solve minimum coins dynamic_programming problem to form amount; return -1 if impossible.\"\"\"",
            ["assert coin_change_min_dp([1, 2, 5], 11) == 3", "assert coin_change_min_dp([2], 3) == -1"],
            "def coin_change_min_dp(coins: list[int], amount: int) -> int:\n    dp = [10**9] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a and dp[a - c] + 1 < dp[a]:\n                dp[a] = dp[a - c] + 1\n    return dp[amount] if dp[amount] < 10**9 else -1",
        ),
        (
            "ALGO-010",
            "def subarray_sum_memoiz_count(nums: list[int], target: int) -> int:\n    \"\"\"Count contiguous subarrays summing to target using prefix-sum memoiz dictionary in O(n).\"\"\"",
            ["assert subarray_sum_memoiz_count([1, 1, 1], 2) == 2", "assert subarray_sum_memoiz_count([1, -1, 0], 0) == 3"],
            "def subarray_sum_memoiz_count(nums: list[int], target: int) -> int:\n    seen = {0: 1}\n    pref = ans = 0\n    for x in nums:\n        pref += x\n        ans += seen.get(pref - target, 0)\n        seen[pref] = seen.get(pref, 0) + 1\n    return ans",
        ),
    ]
    for tid, hdr, tests, ref in algo_specs:
        items.append(({"id": tid, "domain": "algo_competitive", "header": hdr, "unit_tests": tests}, ref))

    # ---- 10 SQL_ANALYTICS tasks (SQL-001..010, completely held-out schemas) ----
    items.append(_sql_task(
        "SQL-001",
        [
            "CREATE TABLE telemetry_events(id INT, node_name TEXT, severity TEXT, latency_ms REAL);",
            "INSERT INTO telemetry_events VALUES (1,'edge-1','ERR',120.0),(2,'edge-1','ERR',80.0),(3,'edge-2','ERR',50.0),(4,'edge-3','WARN',30.0),(5,'edge-1','OK',10.0);",
        ],
        "For severity = 'ERR', return node_name and COUNT(*) AS err_count grouped by node_name keeping nodes with COUNT(*) >= 2, ordered by node_name ASC.",
        "SELECT node_name, COUNT(*) AS err_count FROM telemetry_events WHERE severity = 'ERR' GROUP BY node_name HAVING COUNT(*) >= 2 ORDER BY node_name ASC;",
        [["edge-1", 2]],
    ))
    items.append(_sql_task(
        "SQL-002",
        [
            "CREATE TABLE warehouses(id INT, city TEXT);",
            "CREATE TABLE stock_levels(wh_id INT, qty INT);",
            "INSERT INTO warehouses VALUES (1,'Austin'),(2,'Boise'),(3,'Denver');",
            "INSERT INTO stock_levels VALUES (1,15),(1,25),(3,10);",
        ],
        "Return warehouses.city and COALESCE(SUM(stock_levels.qty), 0) AS total_qty using LEFT JOIN ordered by warehouses.city ASC.",
        "SELECT w.city, COALESCE(SUM(s.qty), 0) AS total_qty FROM warehouses w LEFT JOIN stock_levels s ON w.id = s.wh_id GROUP BY w.id, w.city ORDER BY w.city ASC;",
        [["Austin", 40], ["Boise", 0], ["Denver", 10]],
    ))
    items.append(_sql_task(
        "SQL-003",
        [
            "CREATE TABLE clinic_visits(id INT, dept TEXT, patient TEXT, fee REAL);",
            "INSERT INTO clinic_visits VALUES (1,'Cardio','Ana',300.0),(2,'Cardio','Ben',450.0),(3,'Neuro','Cal',220.0),(4,'Neuro','Dan',220.0);",
        ],
        "Using a CTE with ROW_NUMBER() OVER (PARTITION BY dept ORDER BY fee DESC, id ASC), return dept and patient of the highest-fee visit per dept ordered by dept ASC.",
        "WITH ranked AS (SELECT dept, patient, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY fee DESC, id ASC) AS rn FROM clinic_visits) SELECT dept, patient FROM ranked WHERE rn = 1 ORDER BY dept ASC;",
        [["Cardio", "Ben"], ["Neuro", "Cal"]],
    ))
    items.append(_sql_task(
        "SQL-004",
        [
            "CREATE TABLE ledger_entries(id INT, entry_date TEXT, amount REAL);",
            "INSERT INTO ledger_entries VALUES (1,'2026-01-01',100.0),(2,'2026-01-02',-30.0),(3,'2026-01-03',50.0);",
        ],
        "Return id and running cumulative SUM(amount) OVER (ORDER BY entry_date, id) AS running_total ordered by id ASC.",
        "SELECT id, SUM(amount) OVER (ORDER BY entry_date, id) AS running_total FROM ledger_entries ORDER BY id ASC;",
        [[1, 100.0], [2, 70.0], [3, 120.0]],
    ))
    items.append(_sql_task(
        "SQL-005",
        [
            "CREATE TABLE sensor_readings(unit_id INT, reading_ts INT, temp_c REAL);",
            "INSERT INTO sensor_readings VALUES (10,1,20.0),(10,2,23.5),(20,1,15.0),(20,2,14.0);",
        ],
        "Return unit_id, reading_ts, and temp_c - LAG(temp_c) OVER (PARTITION BY unit_id ORDER BY reading_ts) AS delta_c (including NULL on first reading) ordered by unit_id ASC, reading_ts ASC.",
        "SELECT unit_id, reading_ts, temp_c - LAG(temp_c) OVER (PARTITION BY unit_id ORDER BY reading_ts) AS delta_c FROM sensor_readings ORDER BY unit_id ASC, reading_ts ASC;",
        [[10, 1, None], [10, 2, 3.5], [20, 1, None], [20, 2, -1.0]],
    ))
    items.append(_sql_task(
        "SQL-006",
        [
            "CREATE TABLE support_tickets(id INT, team TEXT, status TEXT);",
            "INSERT INTO support_tickets VALUES (1,'Core','open'),(2,'Core','closed'),(3,'Core','closed'),(4,'Edge','open');",
        ],
        "Return team, SUM(CASE WHEN status='open' THEN 1 ELSE 0 END) AS open_cnt, and SUM(CASE WHEN status='closed' THEN 1 ELSE 0 END) AS closed_cnt grouped by team ordered by team ASC.",
        "SELECT team, SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) AS open_cnt, SUM(CASE WHEN status = 'closed' THEN 1 ELSE 0 END) AS closed_cnt FROM support_tickets GROUP BY team ORDER BY team ASC;",
        [["Core", 1, 2], ["Edge", 1, 0]],
    ))
    items.append(_sql_task(
        "SQL-007",
        [
            "CREATE TABLE ad_campaigns(channel TEXT, spend REAL);",
            "INSERT INTO ad_campaigns VALUES ('Email',25.0),('Search',75.0);",
        ],
        "Return channel and ROUND(100.0 * spend / SUM(spend) OVER (), 2) AS share_pct ordered by channel ASC.",
        "SELECT channel, ROUND(100.0 * spend / SUM(spend) OVER (), 2) AS share_pct FROM ad_campaigns ORDER BY channel ASC;",
        [["Email", 25.0], ["Search", 75.0]],
    ))
    items.append(_sql_task(
        "SQL-008",
        [
            "CREATE TABLE billing_invoices(id INT, issued_on TEXT, status TEXT, total REAL);",
            "INSERT INTO billing_invoices VALUES (1,'2026-03-04','paid',120.0),(2,'2026-03-19','void',999.0),(3,'2026-04-02','paid',80.0),(4,'2026-03-28','paid',30.0);",
        ],
        "Return monthly SUBSTR(issued_on, 1, 7) AS ym and SUM(total) AS paid_sum for status = 'paid' grouped by ym ordered by ym ASC.",
        "SELECT SUBSTR(issued_on, 1, 7) AS ym, SUM(total) AS paid_sum FROM billing_invoices WHERE status = 'paid' GROUP BY ym ORDER BY ym ASC;",
        [["2026-03", 150.0], ["2026-04", 80.0]],
    ))
    items.append(_sql_task(
        "SQL-009",
        [
            "CREATE TABLE courses(id INT, title TEXT);",
            "CREATE TABLE enrollments(course_id INT, student TEXT);",
            "INSERT INTO courses VALUES (1,'Algorithms'),(2,'Compilers'),(3,'Databases');",
            "INSERT INTO enrollments VALUES (1,'Mia'),(3,'Leo');",
        ],
        "Return courses.title for courses with zero rows in enrollments using LEFT JOIN and IS NULL ordered by courses.title ASC.",
        "SELECT c.title FROM courses c LEFT JOIN enrollments e ON c.id = e.course_id WHERE e.course_id IS NULL ORDER BY c.title ASC;",
        [["Compilers"]],
    ))
    items.append(_sql_task(
        "SQL-010",
        [
            "CREATE TABLE scores(athlete TEXT, pts REAL);",
            "INSERT INTO scores VALUES ('Kai',70.0),('Nia',90.0),('Sol',50.0);",
        ],
        "Return athlete ordered ASC where pts is strictly greater than the global AVG(pts) scalar subquery.",
        "SELECT athlete FROM scores WHERE pts > (SELECT AVG(pts) FROM scores) ORDER BY athlete ASC;",
        [["Nia"]],
    ))
    return items


def build_expanded_eval() -> Dict[str, Any]:
    base_rows = [json.loads(l) for l in BASE_EVAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_pairs = _new_tasks_and_refs()

    # Validate every new task against router + reference solution via verifier
    new_rows: List[Dict[str, Any]] = []
    for rec, ref_code in new_pairs:
        routed = NCMInferenceEngine.route_expert(rec["header"], ALL_EXPERTS)
        if routed != rec["domain"]:
            raise AssertionError(f"Router mismatch for {rec['id']}: expected {rec['domain']}, got {routed}")
        ver = run_domain_verifier(
            rec["domain"],
            ref_code,
            unit_tests=rec.get("unit_tests", []),
            required_selectors=rec.get("required_selectors"),
        )
        if not (ver.ast_valid and ver.tests_passed):
            raise AssertionError(f"Reference verification failed for {rec['id']}: {ver.error}")
        new_rows.append(rec)

    all_rows = base_rows + new_rows
    # Check existing 48 tasks route properly too
    per_dom: Dict[str, int] = {}
    for rec in all_rows:
        routed = NCMInferenceEngine.route_expert(rec["header"], ALL_EXPERTS)
        if routed != rec["domain"]:
            raise AssertionError(f"Base router mismatch for {rec['id']}: expected {rec['domain']}, got {routed}")
        per_dom[rec["domain"]] = per_dom.get(rec["domain"], 0) + 1

    OUT_EVAL_PATH.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")
    summary = {"out_path": str(OUT_EVAL_PATH), "total_tasks": len(all_rows), "per_domain": dict(sorted(per_dom.items()))}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_expanded_eval()
