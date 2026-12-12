"""Conservative contract evidence for Python repair lesson retrieval."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from typing import Iterable, Iterator, Optional, Sequence


_KINDS = {
    "bool": "bool", "boolean": "bool", "int": "number", "integer": "number",
    "float": "number", "number": "number", "numeric": "number", "str": "str",
    "string": "str", "dict": "dict", "list": "list", "tuple": "tuple", "set": "set",
}
_RETURN_DOC = re.compile(
    r"\breturns?\s+(?:an?\s+|the\s+)?"
    r"(true\b|false\b|whether\b|boolean\b|bool\b|\w+\s+(?:length|count)\b|"
    r"length\b|count\b|size\b|number\b|numeric\b|integer\b|int\b|float\b|"
    r"string\b|str\b|dict\b|list\b|tuple\b|set\b)",
    re.IGNORECASE,
)
_RAISE_CLAUSE = re.compile(r"\brais(?:e|es|ing)\b[^.;\n]*", re.IGNORECASE)
_EXCEPTION = re.compile(r"\b[A-Z]\w*(?:Error|Exception)\b|\bException\b")
_NO_RAISE = re.compile(
    r"\b(?:never|do not|does not|must not|instead of|rather than|without)\s+rais(?:e|es|ing)\b",
    re.IGNORECASE,
)
_FAILURE_CONDITION = re.compile(
    r"\b(?:invalid|unusable|unsupported|empty|inverted|malformed|disjoint|touching|no overlap|outside)\b", re.IGNORECASE,
)
_DEFAULT_VALUE = re.compile(
    r"\b(?:returns?\s+|(?:length|count|size|result)\s+(?:of|is)\s+)"
    r"(false\b|none\b|0(?:\.0+)?(?!\d|\.\d))",
    re.IGNORECASE,
)


_INVALID_INPUTS = {
    "none": re.compile(r"\b(?:None|null|missing)\b", re.IGNORECASE),
    "non_numeric": re.compile(r"\b(?:non[- ]numeric|wrong types?)\b", re.IGNORECASE),
    "bool": re.compile(r"\b(?:bools?|booleans?|boolean values?)\b", re.IGNORECASE),
    "nan": re.compile(r"\bNaN\b", re.IGNORECASE),
    "negative": re.compile(r"\bnegative\b", re.IGNORECASE),
}


def _documented_failure(doc: str) -> tuple[Optional[str], frozenset[str]]:
    fallback = None
    rejected_inputs = set()
    for sentence in re.split(r"(?<=[.;])\s+|\n\s*\n", doc):
        if not (match := _DEFAULT_VALUE.search(sentence)):
            continue
        condition = sentence[:match.start()] + sentence[match.end():]
        categories = {category for category, pattern in _INVALID_INPUTS.items() if pattern.search(condition)}
        if _FAILURE_CONDITION.search(condition) or categories:
            value = {"false": "false", "none": "none"}.get(match[1].lower(), "zero")
            if fallback is None:
                fallback = value
            if value == fallback == "false":
                rejected_inputs.update(categories)
    return fallback, frozenset(rejected_inputs)


@dataclass(frozen=True)
class RepairContract:
    returns: frozenset[str] = frozenset()
    errors: Optional[frozenset[str]] = None
    fallback: Optional[str] = None
    rejected_inputs: frozenset[str] = frozenset()

    def permits_lesson(self, lesson: RepairContract) -> bool:
        if self.returns and (not lesson.returns or not lesson.returns <= self.returns):
            return False
        if self.errors is not None and self.errors != lesson.errors:
            return False
        return (
            (self.fallback is None or self.fallback == lesson.fallback)
            and self.rejected_inputs <= lesson.rejected_inputs
        )

    def hint_constraint(self) -> str:
        clauses = []
        if self.returns:
            clauses.append("return " + " or ".join(sorted(self.returns)))
        if self.fallback:
            clauses.append("on failure return " + {"false": "False", "zero": "0", "none": "None"}[self.fallback])
        if self.errors:
            clauses.append("raise only " + " or ".join(sorted(self.errors)) + " where specified")
        elif self.errors is not None:
            clauses.append("use the specified return on failure; do not add raises")
        return "; ".join(clauses)


def _function(code: str, name: Optional[str] = None) -> Optional[ast.FunctionDef]:
    try:
        module = ast.parse(code)
    except SyntaxError:
        return None
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    if name is not None:
        return next((node for node in functions if node.name == name), None)
    return functions[-1] if functions else None


def _request_function(prefix: str) -> Optional[ast.FunctionDef]:
    function = _function(prefix)
    if function is not None or not prefix.strip():
        return function
    last = prefix.rstrip().splitlines()[-1]
    if not last.rstrip().endswith(":"):
        return None
    indentation = last[:len(last) - len(last.lstrip())]
    unit = "\t" if "\t" in indentation else "    "
    return _function(f"{prefix}\n{indentation}{unit}pass\n")


def _body_nodes(function: ast.FunctionDef) -> Iterator[tuple[ast.AST, frozenset[str]]]:
    pending: list[tuple[ast.AST, frozenset[str]]] = [(stmt, frozenset()) for stmt in function.body]
    while pending:
        node, caught = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node, caught
        if isinstance(node, ast.Try):
            handlers = frozenset(
                name for handler in node.handlers for name in
                (_exception_names(handler.type) if handler.type is not None else {"BaseException"})
            )
            pending.extend((stmt, caught | handlers) for stmt in node.body)
            pending.extend((stmt, caught) for stmt in node.handlers + node.orelse + node.finalbody)
        else:
            pending.extend((child, caught) for child in ast.iter_child_nodes(node))


def _expression_kind(value: Optional[ast.AST]) -> Optional[str]:
    if value is None or isinstance(value, ast.Constant) and value.value is None:
        return "none"
    if isinstance(value, ast.Constant):
        return _KINDS.get(type(value.value).__name__)
    if isinstance(value, ast.Compare) or isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not):
        return "bool"
    if isinstance(value, ast.BoolOp) and all(_expression_kind(item) == "bool" for item in value.values):
        return "bool"
    if isinstance(value, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(value, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(value, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(value, ast.Tuple):
        return "tuple"
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
        return _KINDS.get(value.func.id)
    if isinstance(value, ast.IfExp):
        body_kind = _expression_kind(value.body)
        return body_kind if body_kind == _expression_kind(value.orelse) else None
    return None


def _exception_names(expr: Optional[ast.AST]) -> set[str]:
    if isinstance(expr, ast.Call):
        return _exception_names(expr.func)
    if isinstance(expr, ast.Name):
        return {expr.id}
    if isinstance(expr, ast.Attribute):
        return {expr.attr}
    if isinstance(expr, ast.Tuple):
        return {name for item in expr.elts for name in _exception_names(item)}
    return {"<unknown>"}


def _invalid_input_example(value: ast.AST) -> Optional[str]:
    if isinstance(value, ast.Constant):
        if value.value is None:
            return "none"
        if isinstance(value.value, bool):
            return "bool"
        if isinstance(value.value, (str, bytes)):
            return "non_numeric"
    if isinstance(value, (ast.List, ast.Dict, ast.Set, ast.Tuple)):
        return "non_numeric"
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
        if isinstance(value.operand, ast.Constant) and type(value.operand.value) in (int, float):
            if value.operand.value > 0:
                return "negative"
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "float":
        if len(value.args) == 1 and isinstance(value.args[0], ast.Constant):
            if str(value.args[0].value).lower() in {"nan", "+nan", "-nan"}:
                return "nan"
    return None


def _test_evidence(tests: Iterable[str], name: str) -> tuple[set[str], set[str], set[str]]:
    kinds: set[str] = set()
    errors: set[str] = set()
    rejected_inputs: set[str] = set()

    def calls_target(expr: Optional[ast.AST]) -> bool:
        return isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == name

    for test in tests:
        try:
            tree = ast.parse(test)
        except SyntaxError:
            continue
        aliases = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign) and calls_target(node.value)
                   for target in node.targets if isinstance(target, ast.Name)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                for comparison in ast.walk(node.test):
                    if not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1:
                        continue
                    if not isinstance(comparison.ops[0], (ast.Eq, ast.Is)):
                        continue
                    left, right = comparison.left, comparison.comparators[0]
                    for subject, expected in ((left, right), (right, left)):
                        call = aliases.get(subject.id) if isinstance(subject, ast.Name) else subject
                        if calls_target(call):
                            kind = _expression_kind(expected)
                            if kind and isinstance(expected, (ast.Constant, ast.List, ast.Dict, ast.Tuple, ast.Set)):
                                kinds.add(kind)
                            if isinstance(expected, ast.Constant) and expected.value is False:
                                for argument in call.args + [keyword.value for keyword in call.keywords]:
                                    if category := _invalid_input_example(argument):
                                        rejected_inputs.add(category)
            if isinstance(node, ast.Try) and any(calls_target(part) for stmt in node.body for part in ast.walk(stmt)):
                for handler in node.handlers:
                    if handler.type is not None:
                        errors.update(_exception_names(handler.type))
    return kinds, errors, rejected_inputs


def _documented_contract(
    function: ast.FunctionDef, tests: Sequence[str], *, verify_rejections: bool = False
) -> RepairContract:
    doc = ast.get_docstring(function) or ""
    observed, tested_errors, tested_rejections = _test_evidence(tests, function.name)
    annotation = function.returns
    if isinstance(annotation, ast.Subscript):
        annotation = annotation.value
    kind = _KINDS.get(annotation.id) if isinstance(annotation, ast.Name) else None
    if kind is None and (match := _RETURN_DOC.search(doc)):
        word = match[1].lower()
        kind = ("bool" if word in {"true", "false", "whether"} else
                "number" if word.split()[-1] in {"length", "count", "size"} else _KINDS.get(word))
    negated_raises = tuple(_NO_RAISE.finditer(doc))
    declared_errors = {name for match in _RAISE_CLAUSE.finditer(doc)
                       if not any(negated.start() <= match.start() < negated.end() for negated in negated_raises)
                       for name in _EXCEPTION.findall(match[0])}
    raises = declared_errors | tested_errors
    fallback, rejected_inputs = _documented_failure(doc)
    if raises:
        errors: Optional[frozenset[str]] = frozenset(raises)
    elif _NO_RAISE.search(doc) or fallback or (
        kind == "bool" and _RETURN_DOC.search(doc) and not _RAISE_CLAUSE.search(doc)
    ):
        errors = frozenset()
    else:
        errors = None
    if fallback is None and kind == "bool" and errors == frozenset():
        fallback = "false"
    if verify_rejections:
        rejected_inputs &= tested_rejections
    return RepairContract(frozenset({kind} if kind else observed), errors, fallback, rejected_inputs)


def request_contract(prefix: str, tests: Sequence[str] = ()) -> RepairContract:
    """Infer explicit return and failure behavior from context and visible checks only."""
    function = _request_function(prefix)
    return _documented_contract(function, tests) if function else RepairContract()


def _implementation_contract(function: ast.FunctionDef) -> RepairContract:
    returns = set()
    raises = set()
    fallbacks = set()
    for node, caught in _body_nodes(function):
        if isinstance(node, ast.Return):
            if kind := _expression_kind(node.value):
                returns.add(kind)
            value = node.value
            for branch in (value.body, value.orelse) if isinstance(value, ast.IfExp) else (value,):
                if isinstance(branch, ast.Constant):
                    if branch.value is False:
                        fallbacks.add("false")
                    elif branch.value is None:
                        fallbacks.add("none")
                    elif type(branch.value) in (int, float) and branch.value == 0:
                        fallbacks.add("zero")
        elif isinstance(node, ast.Raise):
            if "BaseException" not in caught:
                raises.update(_exception_names(node.exc) - caught)
        elif isinstance(node, ast.Assert) and not {"AssertionError", "BaseException", "Exception"} & caught:
            raises.add("AssertionError")
    fallback = next(iter(fallbacks)) if len(fallbacks) == 1 else None
    return RepairContract(frozenset(returns), frozenset(raises), fallback)


def lesson_contract(prefix: str, repaired: str, suffix: str, tests: Sequence[str]) -> RepairContract:
    """Use the verified repair body and recorded tests as evidence about a lesson."""
    target = _request_function(prefix)
    function = _function(prefix + repaired + suffix, target.name) if target else None
    if function is None:
        return RepairContract()
    description = _documented_contract(function, tests, verify_rejections=True)
    implementation = _implementation_contract(function)
    returns = description.returns | implementation.returns
    errors = (description.errors or frozenset()) | (implementation.errors or frozenset())
    fallback = description.fallback or implementation.fallback
    if fallback is None and returns == {"bool"} and not errors:
        fallback = "false"
    return RepairContract(returns, errors, fallback, description.rejected_inputs)


def output_contract_conflict(code: str, prefix: str, expected: RepairContract) -> Optional[str]:
    """Catch explicit mismatches; leave dynamic behavior to executable verification."""
    target = _request_function(prefix)
    function = _function(code, target.name) if target else None
    if function is None:
        return None
    actual = _implementation_contract(function)
    if expected.returns and actual.returns - expected.returns:
        return "repair_return_contract_conflict"
    if expected.errors is not None and (actual.errors or frozenset()) - expected.errors:
        return "repair_error_contract_conflict"
    return None
