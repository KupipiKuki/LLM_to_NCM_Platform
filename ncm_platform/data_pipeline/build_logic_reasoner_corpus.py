"""
Deterministic Leak-Free Corpus Builder for the 10th Specialist (`logic_reasoner`):
Generates:
  - `data/train_v5/pool_a_logic_reasoner.jsonl` (3,000 curated examples across 5 logic/PoT/QA families)
  - `benchmarks/eval_logic_reasoner.jsonl` (30 strictly disjoint held-out evaluation tasks)
Enforces disjoint entity pools, distinct numeric ranges, and 0% normalized hash overlap.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip()).encode("utf-8")).hexdigest()


def _make_syllogism(rng: random.Random, classes: List[str], props: List[str], entities: List[str], idx: int) -> Dict:
    c = rng.choice(classes)
    p = rng.choice(props)
    e = rng.choice(entities)
    mode = idx % 4
    if mode == 0:  # Modus Ponens -> Yes
        header = (
            f"Premise 1: All {c} satisfy {p}.\n"
            f"Premise 2: {e} is one of the {c}.\n"
            f"Question: Does {e} satisfy {p}? Reply with brief reasoning and end with #### Yes or #### No.\n"
            "Reasoning:"
        )
        ans = "Yes"
        reason = f"Since every item in {c} satisfies {p} and {e} belongs to {c}, {e} must satisfy {p}."
    elif mode == 1:  # Modus Tollens -> No
        header = (
            f"Premise 1: All {c} satisfy {p}.\n"
            f"Premise 2: {e} does not satisfy {p}.\n"
            f"Question: Is {e} one of the {c}? Reply with brief reasoning and end with #### Yes or #### No.\n"
            "Reasoning:"
        )
        ans = "No"
        reason = f"If {e} were in {c}, it would satisfy {p}. Since {e} does not satisfy {p}, {e} cannot be in {c}."
    elif mode == 2:  # Transitivity / Disjunctive Syllogism -> Yes
        if (idx // 4) % 2 == 0:
            other_classes = [x for x in classes if x != c]
            c2 = rng.choice(other_classes) if other_classes else "validated modules"
            header = (
                f"Premise 1: All {c} belong to {c2}.\n"
                f"Premise 2: All {c2} satisfy {p}.\n"
                f"Premise 3: {e} is a member of {c}.\n"
                f"Question: Does {e} satisfy {p}? Reply with brief reasoning and end with #### Yes or #### No.\n"
                "Reasoning:"
            )
            reason = f"{e} is in {c}, which is a subset of {c2}, so {e} satisfies {p}."
        else:
            other_props = [x for x in props if x != p]
            p2 = rng.choice(other_props) if other_props else "standby backup mode"
            header = (
                f"Premise 1: {e} runs either {p} or {p2}.\n"
                f"Premise 2: {e} does not run {p2}.\n"
                f"Question: Does {e} run {p}? Reply with brief reasoning and end with #### Yes or #### No.\n"
                "Reasoning:"
            )
            reason = f"Because {e} uses at least one of {p} or {p2} and {p2} is false, {e} must run {p}."
        ans = "Yes"
    else:  # Disjoint exclusion / Contrapositive negation -> No
        if (idx // 4) % 2 == 0:
            header = (
                f"Premise 1: No {c} satisfy {p}.\n"
                f"Premise 2: {e} is one of the {c}.\n"
                f"Question: Does {e} satisfy {p}? Reply with brief reasoning and end with #### Yes or #### No.\n"
                "Reasoning:"
            )
            reason = f"Since no item in {c} satisfies {p} and {e} is in {c}, {e} cannot satisfy {p}."
        else:
            header = (
                f"Premise 1: Everything in {c} satisfies {p}.\n"
                f"Premise 2: {e} does not satisfy {p}.\n"
                f"Question: Does {e} belong to {c}? Reply with brief reasoning and end with #### Yes or #### No.\n"
                "Reasoning:"
            )
            reason = f"Every element in {c} must satisfy {p}, and {e} fails {p}, so {e} does not belong to {c}."
        ans = "No"

    full_code = f"{header}\n{reason}\n#### {ans}"
    return {
        "id": f"SYL-{idx}",
        "domain": "logic_reasoner",
        "header": header,
        "full_code": full_code,
        "unit_tests": [f"expected:{ans}"],
    }


def _make_word_problem(rng: random.Random, items: List[str], num_range: Tuple[int, int], idx: int) -> Dict:
    lo, hi = num_range
    item = rng.choice(items)
    mode = idx % 3
    if mode == 0:
        a = rng.randint(lo, hi)
        b = rng.randint(2, 6)
        c = rng.randint(1, 5)
        ans = a * b + c
        header = (
            f"Question: A lab stocks {a} crates of {item} on shelf 1, receives {b} times as many total across {b} racks, "
            f"then adds {c} spare {item}. Wait: total is ({a} * {b}) + {c}. How many {item} are there in total?\n"
            "Reasoning:"
        )
        reason = f"Step 1: {a} * {b} = {a * b}.\nStep 2: {a * b} + {c} = {ans}."
    elif mode == 1:
        a = rng.randint(lo, hi) * 2
        b = rng.randint(3, 9)
        half = a // 2
        sub = a + half
        ans = sub - b
        header = (
            f"Question: Team A built {a} {item} in week 1, half as many in week 2, and retired {b} units. "
            f"How many active {item} remain?\nReasoning:"
        )
        reason = f"Step 1: Half of {a} is {half}.\nStep 2: {a} + {half} = {sub}.\nStep 3: {sub} - {b} = {ans}."
    else:
        rate = rng.randint(lo, lo + 12)
        hrs = rng.randint(2, 7)
        loss = rng.randint(1, rate)
        ans = rate * hrs - loss
        header = (
            f"Question: A generator outputs {rate} {item} per hour for {hrs} hours, minus a {loss}-unit calibration loss. "
            "What is the net total?\nReasoning:"
        )
        reason = f"Step 1: {rate} * {hrs} = {rate * hrs}.\nStep 2: {rate * hrs} - {loss} = {ans}."

    full_code = f"{header}\n{reason}\n#### {ans}"
    return {
        "id": f"MATH-{idx}",
        "domain": "logic_reasoner",
        "header": header,
        "full_code": full_code,
        "unit_tests": [f"expected:{ans}"],
    }


def _make_boolean_logic(rng: random.Random, vars_pool: List[str], idx: int) -> Dict:
    v1, v2, v3 = rng.sample(vars_pool, 3)
    b1 = rng.choice([True, False])
    b2 = rng.choice([True, False])
    b3 = rng.choice([True, False])
    mode = idx % 3
    if mode == 0:
        expr_str = f"({v1} and not {v2}) or {v3}"
        left = b1 and (not b2)
        ans = left or b3
        reason = (
            f"Step 1: ({v1} and not {v2}) = ({b1} and {not b2}) = {left}.\n"
            f"Step 2: {left} or {v3} ({b3}) = {ans}."
        )
    elif mode == 1:
        expr_str = f"(not {v1} or {v2}) and {v3}"
        left = (not b1) or b2
        ans = left and b3
        reason = (
            f"Step 1: (not {v1} or {v2}) = ({not b1} or {b2}) = {left}.\n"
            f"Step 2: {left} and {v3} ({b3}) = {ans}."
        )
    else:
        expr_str = f"({v1} != {v2}) and not ({v2} and {v3})"
        left = b1 != b2
        mid = b2 and b3
        right = not mid
        ans = left and right
        reason = (
            f"Step 1: ({v1} != {v2}) = ({b1} != {b2}) = {left}.\n"
            f"Step 2: not ({v2} and {v3}) = not ({b2} and {b3}) = {right}.\n"
            f"Step 3: {left} and {right} = {ans}."
        )

    header = (
        f"Given boolean flags: {v1}={b1}, {v2}={b2}, {v3}={b3}.\n"
        f"Question: Evaluate `{expr_str}` as True or False.\nReasoning:"
    )
    full_code = f"{header}\n{reason}\n#### {ans}"
    return {
        "id": f"BOOL-{idx}",
        "domain": "logic_reasoner",
        "header": header,
        "full_code": full_code,
        "unit_tests": [f"expected:{ans}"],
    }


def _make_ordering(rng: random.Random, names: List[str], attr: str, idx: int) -> Dict:
    a, b, c = rng.sample(names, 3)
    if idx % 2 == 0:
        header = (
            f"Premise 1: {a} has higher {attr} than {b}.\n"
            f"Premise 2: {b} has higher {attr} than {c}.\n"
            f"Question: Which item has the highest {attr}: {a}, {b}, or {c}?\nReasoning:"
        )
        ans = a
        reason = f"Ordering from highest to lowest {attr} is {a} > {b} > {c}, so {a} is highest."
    else:
        header = (
            f"Premise 1: {a} has lower {attr} than {b}.\n"
            f"Premise 2: {c} has higher {attr} than {b}.\n"
            f"Question: Which item has the lowest {attr}: {a}, {b}, or {c}?\nReasoning:"
        )
        ans = a
        reason = f"Ordering from lowest to highest {attr} is {a} < {b} < {c}, so {a} is lowest."
    full_code = f"{header}\n{reason}\n#### {ans}"
    return {
        "id": f"ORD-{idx}",
        "domain": "logic_reasoner",
        "header": header,
        "full_code": full_code,
        "unit_tests": [f"expected:{ans}"],
    }


def _make_stem_mcq(rng: random.Random, bank: List[Tuple[str, List[str], int]], idx: int) -> Dict:
    q, choices, correct_idx = bank[idx % len(bank)]
    perm = list(range(len(choices)))
    rng.shuffle(perm)
    labels = ["A", "B", "C", "D"]
    lines = [f"Question: {q}"]
    correct_label = "A"
    for pos, orig_idx in enumerate(perm):
        lbl = labels[pos]
        lines.append(f"{lbl}. {choices[orig_idx]}")
        if orig_idx == correct_idx:
            correct_label = lbl
    header = "\n".join(lines) + "\nAnswer:"
    full_code = f"{header} {correct_label}"
    return {
        "id": f"MCQ-{idx}",
        "domain": "logic_reasoner",
        "header": header,
        "full_code": full_code,
        "unit_tests": [f"expected:{correct_label}"],
    }


TRAIN_CLASSES = [
    "centrifugal pumps", "induction motors", "sorted arrays", "hash maps",
    "step-down transformers", "FIFO queues", "lithium cells", "optical sensors",
]
TRAIN_PROPS = [
    "thermal overload protection", "O(1) key lookup", "deterministic termination",
    "insulated copper windings", "periodic calibration", "voltage regulation",
]
TRAIN_ENTITIES = [
    "Device P1", "Module K4", "Container R7", "Node B2",
    "Relay X9", "Buffer M3", "Valve T5", "Sensor D6",
]
TRAIN_ITEMS = ["resistors", "packets", "bolts", "tiles", "cells", "frames"]
TRAIN_VARS = ["alpha", "beta", "gamma", "delta", "flag_x", "flag_y"]
TRAIN_NAMES = ["Server Alpha", "Server Beta", "Server Gamma", "Cluster East", "Cluster West"]
TRAIN_ATTRS = ["throughput", "latency", "priority", "efficiency"]
TRAIN_STEM_BANK: List[Tuple[str, List[str], int]] = [
    ("Which data structure processes elements strictly in First-In First-Out (FIFO) order?", ["Stack", "Queue", "Binary Heap", "Hash Table"], 1),
    ("What is the SI unit of electrical resistance?", ["Volt", "Ampere", "Ohm", "Watt"], 2),
    ("Which HTTP status code indicates a resource was not found?", ["200", "301", "404", "500"], 2),
    ("What is the average time complexity of binary search on a sorted array of length n?", ["O(1)", "O(log n)", "O(n)", "O(n^2)"], 1),
    ("Which logic gate outputs True only when both inputs are True?", ["OR", "XOR", "AND", "NOR"], 2),
    ("Which planet in our solar system has the largest mass?", ["Earth", "Mars", "Jupiter", "Venus"], 2),
    ("In SQL, which clause filters grouped aggregate rows after GROUP BY?", ["WHERE", "HAVING", "ORDER BY", "DISTINCT"], 1),
    ("Which gas makes up roughly 78% of Earth's atmosphere?", ["Oxygen", "Carbon Dioxide", "Nitrogen", "Argon"], 2),
    ("What is the SI unit of electrical power?", ["Joule", "Watt", "Coulomb", "Henry"], 1),
    ("What is the chemical symbol for Sodium?", ["So", "Na", "Sn", "Si"], 1),
    ("Which sorting algorithm guarantees O(n log n) worst-case time complexity?", ["QuickSort", "Insertion Sort", "Merge Sort", "Bubble Sort"], 2),
    ("In Python, which keyword defines an anonymous inline function?", ["def", "func", "lambda", "yield"], 2),
    ("Which TCP/IP port number is the default for HTTPS traffic?", ["22", "80", "443", "3306"], 2),
    ("In digital circuits, which logic gate outputs True when inputs differ?", ["AND", "XOR", "NOR", "NAND"], 1),
    ("What is the derivative of f(x) = x^3 with respect to x?", ["x^2", "3*x", "3*x^2", "x^4 / 4"], 2),
    ("Which SI unit measures electrical capacitance?", ["Tesla", "Farad", "Weber", "Siemens"], 1),
    ("Which SQL statement removes an entire table definition and its rows permanently?", ["DELETE", "TRUNCATE", "DROP TABLE", "ALTER"], 2),
    ("What is the binary representation of decimal integer 13?", ["1011", "1100", "1101", "1110"], 2),
    ("In thermodynamics, which law states energy cannot be created or destroyed?", ["Zeroth", "First", "Second", "Third"], 1),
    ("Which HTTP method is defined as idempotent for updating a resource at a known URI?", ["POST", "PUT", "CONNECT", "PATCH"], 1),
    ("What is the atomic number of Carbon?", ["4", "6", "8", "12"], 1),
    ("In AC power systems, reactive power Q is measured in which unit?", ["kW", "kVA", "kVAR", "kWh"], 2),
    ("Which Python standard library module provides ordered O(log n) array insertion helpers?", ["heapq", "bisect", "collections", "itertools"], 1),
    ("Which planet has the most prominent icy ring system in the solar system?", ["Uranus", "Saturn", "Neptune", "Mars"], 1),
    ("In relational databases, what prevents orphan foreign-key references?", ["View caching", "Referential integrity", "Sharding", "Denormalization"], 1),
    ("What is the value of log base 2 of 64?", ["4", "5", "6", "8"], 2),
    ("Which particle carries a negative elementary electric charge?", ["Proton", "Neutron", "Electron", "Photon"], 2),
    ("In Git, which command creates a new commit that cleanly undoes an earlier commit?", ["git reset --hard", "git revert", "git clean -f", "git stash"], 1),
    ("What is the determinant of the 2x2 identity matrix?", ["0", "1", "2", "-1"], 1),
    ("Which protocol resolves a domain name to an IP address?", ["ARP", "DHCP", "DNS", "ICMP"], 2),
]

EVAL_CLASSES = ["synchronous generators", "red-black trees", "AC microgrids", "isolated sandboxes"]
EVAL_PROPS = ["rotor excitation windings", "O(log n) worst-case height", "frequency droop control", "timeout containment"]
EVAL_ENTITIES = ["Unit G1", "Tree Z9", "Feeder Q4", "Worker V2"]
EVAL_ITEMS = ["turbines", "wafers", "switches", "photons"]
EVAL_VARS = ["p_flag", "q_flag", "r_flag", "s_flag"]
EVAL_NAMES = ["Node Orion", "Node Vega", "Node Sirius", "Node Rigel"]
EVAL_ATTRS = ["bandwidth", "reliability"]
EVAL_STEM_BANK: List[Tuple[str, List[str], int]] = [
    ("Which data structure enforces Last-In First-Out (LIFO) access?", ["Queue", "Stack", "B-Tree", "Ring Buffer"], 1),
    ("In Ohm's law V = I * R, if current is 3 A and resistance is 4 Ohms, what is voltage V?", ["0.75 V", "7 V", "12 V", "1.33 V"], 2),
    ("Which HTTP status code represents a client request that passes validation syntax but fails semantic rules?", ["201", "204", "422", "502"], 2),
    ("Which planet is known for having the shortest orbital period around the Sun?", ["Venus", "Mercury", "Mars", "Neptune"], 1),
    ("In propositional logic, P -> Q is logically equivalent to which contrapositive?", ["Q -> P", "not Q -> not P", "not P -> not Q", "P and not Q"], 1),
    ("What does a hash function return when mapping arbitrary keys to fixed buckets?", ["Sorted linked list", "Fixed-width digest", "Recursive AST", "TCP socket"], 1),
]


def build_corpora(train_out: Path, bench_out: Path, train_count: int = 3000, bench_count: int = 30) -> Dict[str, int]:
    rng_train = random.Random(101)
    rng_eval = random.Random(909)

    # Generate held-out benchmark first so we enforce 0% overlap strictly
    eval_records: List[Dict] = []
    seen_eval: Set[str] = set()
    idx = 0
    while len(eval_records) < bench_count:
        fam = len(eval_records) % 5
        if fam == 0:
            rec = _make_syllogism(rng_eval, EVAL_CLASSES, EVAL_PROPS, EVAL_ENTITIES, idx)
        elif fam == 1:
            rec = _make_word_problem(rng_eval, EVAL_ITEMS, (41, 89), idx)
        elif fam == 2:
            rec = _make_boolean_logic(rng_eval, EVAL_VARS, idx)
        elif fam == 3:
            rec = _make_ordering(rng_eval, EVAL_NAMES, rng_eval.choice(EVAL_ATTRS), idx)
        else:
            rec = _make_stem_mcq(rng_eval, EVAL_STEM_BANK, idx)
        idx += 1
        fp = _fp(rec["header"])
        if fp not in seen_eval:
            seen_eval.add(fp)
            eval_records.append(rec)

    train_records: List[Dict] = []
    seen_train: Set[str] = set()
    t_idx = 0
    while len(train_records) < train_count and t_idx < train_count * 6:
        fam = len(train_records) % 4
        if fam == 0:
            rec = _make_syllogism(rng_train, TRAIN_CLASSES, TRAIN_PROPS, TRAIN_ENTITIES, t_idx)
        elif fam == 1:
            rec = _make_word_problem(rng_train, TRAIN_ITEMS, (4, 38), t_idx)
        elif fam == 2:
            rec = _make_boolean_logic(rng_train, TRAIN_VARS, t_idx)
        else:
            rec = _make_ordering(rng_train, TRAIN_NAMES, rng_train.choice(TRAIN_ATTRS), t_idx)
        t_idx += 1
        fp = _fp(rec["header"])
        if fp in seen_eval or fp in seen_train:
            continue
        seen_train.add(fp)
        train_records.append(rec)

    bench_out.parent.mkdir(parents=True, exist_ok=True)
    train_out.parent.mkdir(parents=True, exist_ok=True)
    bench_out.write_text("\n".join(json.dumps(r) for r in eval_records) + "\n", encoding="utf-8")
    train_out.write_text("\n".join(json.dumps(r) for r in train_records) + "\n", encoding="utf-8")
    return {"train_count": len(train_records), "bench_count": len(eval_records), "leakage": len(seen_train & seen_eval)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free logic_reasoner training & benchmark corpora.")
    parser.add_argument("--train-out", type=str, default="data/train_v5/pool_a_logic_reasoner.jsonl")
    parser.add_argument("--bench-out", type=str, default="benchmarks/eval_logic_reasoner.jsonl")
    parser.add_argument("--train-count", type=int, default=3000)
    parser.add_argument("--bench-count", type=int, default=30)
    args = parser.parse_args()
    stats = build_corpora(Path(args.train_out), Path(args.bench_out), args.train_count, args.bench_count)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
