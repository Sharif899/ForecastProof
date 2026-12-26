"""SQL style cohort queries over in memory rows, parsed safely by hand.

Supported grammar, deliberately small and fully documented:

``SELECT col, COUNT(*), AVG(col) FROM data WHERE age >= 30 AND city = 'Lagos'
GROUP BY city HAVING COUNT(*) > 5 ORDER BY COUNT(*) DESC LIMIT 10``

No string is ever evaluated as code. Identifiers must exist in the data,
literals are numbers or single quoted strings, and every operator is one of
a fixed list. That keeps analyst style questions possible without an
injection surface.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Sequence

from .errors import QueryError
from .stats import mean, median
from .utils import columns_of, is_missing, require_rows, safe_ratio, try_float

TOKEN_PATTERN = re.compile(
    r"""\s*(?:(?P<string>'(?:[^']|'')*')|(?P<number>[+-]?\d+(?:\.\d+)?)|(?P<op>>=|<=|<>|!=|=|>|<)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<punct>[(),*]))"""
)
AGGREGATES = {"COUNT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV"}
KEYWORDS = {
    "SELECT", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER", "LIMIT",
    "AND", "OR", "NOT", "IN", "IS", "NULL", "ASC", "DESC", "AS", "BETWEEN",
    "LIKE", "DISTINCT",
}


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens = self._tokenise(text)
        self.position = 0

    @staticmethod
    def _tokenise(text: str) -> list[tuple[str, str]]:
        if not text or not text.strip():
            raise QueryError("query is empty")
        if ";" in text:
            raise QueryError("semicolons are not allowed, one query at a time")
        tokens: list[tuple[str, str]] = []
        index = 0
        while index < len(text):
            if text[index].isspace():
                index += 1
                continue
            match = TOKEN_PATTERN.match(text, index)
            if not match or match.end() == index:
                raise QueryError(f"unexpected character at position {index}: {text[index]!r}")
            kind = match.lastgroup or "name"
            tokens.append((kind, match.group(kind)))
            index = match.end()
        return tokens

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def advance(self) -> tuple[str, str]:
        token = self.peek()
        if token is None:
            raise QueryError("unexpected end of query")
        self.position += 1
        return token

    def expect_keyword(self, word: str) -> None:
        token = self.advance()
        if token[0] != "name" or token[1].upper() != word:
            raise QueryError(f"expected {word}, found {token[1]!r}")

    def accept_keyword(self, word: str) -> bool:
        token = self.peek()
        if token and token[0] == "name" and token[1].upper() == word:
            self.position += 1
            return True
        return False

    def expect_punct(self, symbol: str) -> None:
        token = self.advance()
        if token != ("punct", symbol):
            raise QueryError(f"expected {symbol!r}, found {token[1]!r}")

    def accept_punct(self, symbol: str) -> bool:
        if self.peek() == ("punct", symbol):
            self.position += 1
            return True
        return False

    def parse_query(self) -> dict[str, Any]:
        self.expect_keyword("SELECT")
        distinct = self.accept_keyword("DISTINCT")
        select_items = [self._parse_select_item()]
        while self.accept_punct(","):
            select_items.append(self._parse_select_item())
        self.expect_keyword("FROM")
        table = self.advance()
        if table[0] != "name":
            raise QueryError("FROM needs a table name such as data")
        where = None
        if self.accept_keyword("WHERE"):
            where = self._parse_condition()
        group_by: list[str] = []
        if self.accept_keyword("GROUP"):
            self.expect_keyword("BY")
            group_by.append(self._parse_column())
            while self.accept_punct(","):
                group_by.append(self._parse_column())
        having = None
        if self.accept_keyword("HAVING"):
            having = self._parse_condition(allow_aggregate=True)
        order_by = None
        if self.accept_keyword("ORDER"):
            self.expect_keyword("BY")
            order_by = self._parse_order_item()
        limit = None
        if self.accept_keyword("LIMIT"):
            token = self.advance()
            if token[0] != "number" or "." in token[1] or int(token[1]) < 0:
                raise QueryError("LIMIT needs a non negative whole number")
            limit = int(token[1])
        if self.peek() is not None:
            raise QueryError(f"unexpected trailing token {self.peek()[1]!r}")
        return {
            "distinct": distinct,
            "select": select_items,
            "table": table[1],
            "where": where,
            "group_by": group_by,
            "having": having,
            "order_by": order_by,
            "limit": limit,
        }

    def _parse_column(self) -> str:
        token = self.advance()
        if token[0] != "name" or token[1].upper() in KEYWORDS:
            raise QueryError(f"expected a column name, found {token[1]!r}")
        return token[1]

    def _parse_select_item(self) -> dict[str, Any]:
        if self.accept_punct("*"):
            return {"kind": "star"}
        token = self.peek()
        if token and token[0] == "name" and token[1].upper() in AGGREGATES:
            item = self._parse_aggregate()
        else:
            item = {"kind": "column", "column": self._parse_column()}
        if self.accept_keyword("AS"):
            alias = self.advance()
            if alias[0] != "name":
                raise QueryError("alias must be a name")
            item["alias"] = alias[1]
        return item

    def _parse_aggregate(self) -> dict[str, Any]:
        name = self.advance()[1].upper()
        self.expect_punct("(")
        if self.accept_punct("*"):
            if name != "COUNT":
                raise QueryError("only COUNT accepts *")
            argument = "*"
        else:
            argument = self._parse_column()
        self.expect_punct(")")
        return {"kind": "aggregate", "function": name, "column": argument}

    def _parse_order_item(self) -> dict[str, Any]:
        token = self.peek()
        if token and token[0] == "name" and token[1].upper() in AGGREGATES:
            item = self._parse_aggregate()
        else:
            item = {"kind": "column", "column": self._parse_column()}
        item["descending"] = False
        if self.accept_keyword("DESC"):
            item["descending"] = True
        else:
            self.accept_keyword("ASC")
        return item

    def _parse_condition(self, *, allow_aggregate: bool = False) -> dict[str, Any]:
        left = self._parse_and(allow_aggregate=allow_aggregate)
        while self.accept_keyword("OR"):
            right = self._parse_and(allow_aggregate=allow_aggregate)
            left = {"kind": "or", "left": left, "right": right}
        return left

    def _parse_and(self, *, allow_aggregate: bool = False) -> dict[str, Any]:
        left = self._parse_atom(allow_aggregate=allow_aggregate)
        while self.accept_keyword("AND"):
            right = self._parse_atom(allow_aggregate=allow_aggregate)
            left = {"kind": "and", "left": left, "right": right}
        return left

    def _parse_atom(self, *, allow_aggregate: bool = False) -> dict[str, Any]:
        if self.accept_keyword("NOT"):
            return {"kind": "not", "child": self._parse_atom(allow_aggregate=allow_aggregate)}
        if self.accept_punct("("):
            child = self._parse_condition(allow_aggregate=allow_aggregate)
            self.expect_punct(")")
            return child
        token = self.peek()
        if allow_aggregate and token and token[0] == "name" and token[1].upper() in AGGREGATES:
            left: dict[str, Any] = self._parse_aggregate()
        else:
            left = {"kind": "column", "column": self._parse_column()}
        if self.accept_keyword("IS"):
            negated = self.accept_keyword("NOT")
            self.expect_keyword("NULL")
            return {"kind": "is_null", "left": left, "negated": negated}
        if self.accept_keyword("IN"):
            self.expect_punct("(")
            values = [self._parse_literal()]
            while self.accept_punct(","):
                values.append(self._parse_literal())
            self.expect_punct(")")
            return {"kind": "in", "left": left, "values": values}
        if self.accept_keyword("BETWEEN"):
            low = self._parse_literal()
            self.expect_keyword("AND")
            high = self._parse_literal()
            return {"kind": "between", "left": left, "low": low, "high": high}
        if self.accept_keyword("LIKE"):
            pattern = self._parse_literal()
            if not isinstance(pattern, str):
                raise QueryError("LIKE needs a quoted pattern")
            return {"kind": "like", "left": left, "pattern": pattern}
        operator = self.advance()
        if operator[0] != "op":
            raise QueryError(f"expected a comparison operator, found {operator[1]!r}")
        right = self._parse_literal()
        return {"kind": "compare", "left": left, "operator": operator[1], "right": right}

    def _parse_literal(self) -> Any:
        token = self.advance()
        if token[0] == "number":
            return float(token[1]) if "." in token[1] else int(token[1])
        if token[0] == "string":
            return token[1][1:-1].replace("''", "'")
        if token[0] == "name" and token[1].upper() in {"TRUE", "FALSE"}:
            return token[1].upper() == "TRUE"
        raise QueryError(f"expected a literal value, found {token[1]!r}")


def parse_query(text: str) -> dict[str, Any]:
    return _Parser(text).parse_query()


def _operand_value(operand: dict[str, Any], row: dict[str, Any], group_rows: Sequence[dict[str, Any]] | None) -> Any:
    if operand["kind"] == "column":
        return row.get(operand["column"])
    if operand["kind"] == "aggregate":
        if group_rows is None:
            raise QueryError("aggregate used outside a grouping context")
        return _aggregate(operand["function"], operand["column"], group_rows)
    raise QueryError(f"unknown operand kind {operand['kind']!r}")


def _compare(left: Any, operator: str, right: Any) -> bool:
    if is_missing(left):
        return False
    left_number = try_float(left)
    right_number = try_float(right)
    if left_number is not None and right_number is not None:
        a, b = left_number, right_number
    elif (left_number is None) != (right_number is None) and operator in {">", "<", ">=", "<="}:
        raise QueryError(
            f"cannot order compare numeric and non numeric values: {left!r} {operator} {right!r}"
        )
    else:
        a, b = str(left), str(right)
    if operator == "=":
        return a == b
    if operator in {"!=", "<>"}:
        return a != b
    if operator == ">":
        return a > b
    if operator == "<":
        return a < b
    if operator == ">=":
        return a >= b
    if operator == "<=":
        return a <= b
    raise QueryError(f"unknown operator {operator!r}")


def _evaluate(node: dict[str, Any], row: dict[str, Any], group_rows: Sequence[dict[str, Any]] | None = None) -> bool:
    kind = node["kind"]
    if kind == "and":
        return _evaluate(node["left"], row, group_rows) and _evaluate(node["right"], row, group_rows)
    if kind == "or":
        return _evaluate(node["left"], row, group_rows) or _evaluate(node["right"], row, group_rows)
    if kind == "not":
        return not _evaluate(node["child"], row, group_rows)
    if kind == "compare":
        return _compare(_operand_value(node["left"], row, group_rows), node["operator"], node["right"])
    if kind == "is_null":
        missing = is_missing(_operand_value(node["left"], row, group_rows))
        return not missing if node["negated"] else missing
    if kind == "in":
        value = _operand_value(node["left"], row, group_rows)
        return any(_compare(value, "=", candidate) for candidate in node["values"])
    if kind == "between":
        value = _operand_value(node["left"], row, group_rows)
        return _compare(value, ">=", node["low"]) and _compare(value, "<=", node["high"])
    if kind == "like":
        value = _operand_value(node["left"], row, group_rows)
        if is_missing(value):
            return False
        pattern = re.escape(node["pattern"]).replace("%", ".*").replace("_", ".")
        return re.fullmatch(pattern, str(value), flags=re.IGNORECASE) is not None
    raise QueryError(f"unknown condition kind {kind!r}")


def _aggregate(function: str, column: str, rows: Sequence[dict[str, Any]]) -> Any:
    if function == "COUNT":
        if column == "*":
            return len(rows)
        return sum(1 for row in rows if not is_missing(row.get(column)))
    values = [try_float(row.get(column)) for row in rows]
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    if function == "SUM":
        return sum(numbers)
    if function == "AVG":
        return mean(numbers)
    if function == "MIN":
        return min(numbers)
    if function == "MAX":
        return max(numbers)
    if function == "MEDIAN":
        return median(numbers)
    if function == "STDDEV":
        from .stats import stdev

        return stdev(numbers) if len(numbers) > 1 else 0.0
    raise QueryError(f"unknown aggregate {function!r}")


def _output_name(item: dict[str, Any]) -> str:
    if "alias" in item:
        return item["alias"]
    if item["kind"] == "column":
        return item["column"]
    if item["kind"] == "aggregate":
        return f"{item['function'].lower()}_{item['column']}"
    return "*"


def _referenced_columns(node: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        if node.get("kind") in {"column", "aggregate"} and node.get("column") not in {None, "*"}:
            found.add(node["column"])
        for value in node.values():
            found |= _referenced_columns(value)
    elif isinstance(node, list):
        for value in node:
            found |= _referenced_columns(value)
    return found


def run_query(rows: Sequence[dict[str, Any]], text: str) -> dict[str, Any]:
    """Run one cohort query and return rows plus execution facts."""
    require_rows(rows)
    query = parse_query(text)
    available = set(columns_of(rows))
    referenced = _referenced_columns(query)
    aliases = {item["alias"] for item in query["select"] if "alias" in item}
    order_by = query.get("order_by") or {}
    if order_by.get("kind") == "column" and order_by.get("column") in aliases:
        referenced.discard(order_by["column"])
    unknown = sorted(referenced - available)
    if unknown:
        raise QueryError(f"unknown columns: {', '.join(unknown)}")
    filtered = [row for row in rows if query["where"] is None or _evaluate(query["where"], row)]
    has_aggregate = any(item["kind"] == "aggregate" for item in query["select"])
    group_by: list[str] = query["group_by"]
    results: list[dict[str, Any]] = []
    if group_by or has_aggregate:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        if group_by:
            for row in filtered:
                key = tuple(None if is_missing(row.get(column)) else row.get(column) for column in group_by)
                groups[key].append(row)
        else:
            groups[()] = list(filtered)
        for key in sorted(groups, key=lambda item: tuple(str(part) for part in item)):
            members = groups[key]
            representative = {column: value for column, value in zip(group_by, key)}
            if query["having"] is not None and not _evaluate(query["having"], representative, members):
                continue
            output: dict[str, Any] = {}
            for item in query["select"]:
                if item["kind"] == "star":
                    raise QueryError("SELECT * cannot be combined with grouping or aggregates")
                if item["kind"] == "column":
                    if item["column"] not in group_by:
                        raise QueryError(f"column {item['column']!r} must appear in GROUP BY")
                    output[_output_name(item)] = representative[item["column"]]
                else:
                    output[_output_name(item)] = _aggregate(item["function"], item["column"], members)
            if query["order_by"] is not None:
                order = query["order_by"]
                if order["kind"] == "aggregate":
                    output["__order__"] = _aggregate(order["function"], order["column"], members)
                elif order["column"] in output:
                    output["__order__"] = output[order["column"]]
                elif order["column"] in group_by:
                    output["__order__"] = representative[order["column"]]
                else:
                    raise QueryError("ORDER BY column must be selected or grouped")
            results.append(output)
    else:
        for row in filtered:
            if len(query["select"]) == 1 and query["select"][0]["kind"] == "star":
                output = dict(row)
            else:
                output = {}
                for item in query["select"]:
                    if item["kind"] == "star":
                        raise QueryError("SELECT * cannot be combined with named columns")
                    output[_output_name(item)] = row.get(item["column"])
            if query["order_by"] is not None:
                order = query["order_by"]
                if order["kind"] != "column":
                    raise QueryError("ORDER BY aggregate needs grouping")
                output["__order__"] = row.get(order["column"])
            results.append(output)
    if query["distinct"]:
        seen: set[str] = set()
        unique_results = []
        for item in results:
            key = repr(sorted((key, value) for key, value in item.items() if key != "__order__"))
            if key not in seen:
                seen.add(key)
                unique_results.append(item)
        results = unique_results
    if query["order_by"] is not None:
        descending = query["order_by"]["descending"]

        def sort_key(item: dict[str, Any]) -> tuple[int, float, str]:
            value = item.get("__order__")
            number = try_float(value)
            if number is not None:
                return (0, number, "")
            return (1, 0.0, "" if value is None else str(value))

        results.sort(key=sort_key, reverse=descending)
        for item in results:
            item.pop("__order__", None)
    if query["limit"] is not None:
        results = results[: query["limit"]]
    return {
        "query": text,
        "input_rows": len(rows),
        "matched_rows": len(filtered),
        "matched_share": safe_ratio(len(filtered), len(rows)),
        "result_rows": len(results),
        "results": results,
    }


def cohort_summary(rows: Sequence[dict[str, Any]], column: str, target: str) -> dict[str, Any]:
    """Target rate per cohort value, the analyst question behind most queries."""
    require_rows(rows)
    text = (
        f"SELECT {column}, COUNT(*) AS rows_count, AVG({target}) AS target_rate "
        f"FROM data GROUP BY {column} ORDER BY rows_count DESC"
    )
    try:
        return run_query(rows, text)
    except QueryError:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row.get(column))].append(row)
        results = []
        for label, members in sorted(groups.items(), key=lambda item: -len(item[1])):
            rates = [try_float(row.get(target)) for row in members]
            numbers = [value for value in rates if value is not None]
            results.append(
                {"cohort": label, "rows_count": len(members), "target_rate": mean(numbers) if numbers else None}
            )
        return {"results": results, "input_rows": len(rows), "result_rows": len(results)}
