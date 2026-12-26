"""Report export to JSON, CSV and a light standalone HTML page.

HTML output escapes every value, loads no external asset, runs no script and
uses a light palette only. A report must be safe to open from disk and safe
to share with a reviewer who does not trust the sender.
"""

from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path
from typing import Any, Sequence

from .errors import ReportError
from .utils import atomic_write_text, clean_number


def to_json_text(payload: Any) -> str:
    return json.dumps(clean_number(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_json(payload: Any, path: str | Path) -> Path:
    return atomic_write_text(path, to_json_text(payload))


def flatten(payload: Any, *, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries into dotted keys for CSV export."""
    flat: dict[str, Any] = {}
    if isinstance(payload, dict):
        for key in sorted(payload, key=str):
            name = f"{prefix}.{key}" if prefix else str(key)
            flat.update(flatten(payload[key], prefix=name))
    elif isinstance(payload, (list, tuple)):
        if payload and all(isinstance(item, (int, float, str, bool)) or item is None for item in payload):
            flat[prefix] = "; ".join("" if item is None else str(item) for item in payload)
        else:
            for index, item in enumerate(payload):
                flat.update(flatten(item, prefix=f"{prefix}[{index}]"))
    else:
        flat[prefix] = payload
    return flat


def to_csv_text(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        raise ReportError("CSV export needs at least one row")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in columns})
    return buffer.getvalue()


def write_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    return atomic_write_text(path, to_csv_text(rows))


def metrics_csv_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    flat = flatten(clean_number(payload))
    return [
        {"metric": key, "value": value}
        for key, value in sorted(flat.items())
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]


def _format_value(value: Any) -> str:
    if value is None:
        return "not available"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))
    return str(value)


def _render_node(value: Any, depth: int = 0) -> str:
    if depth > 8:
        return f"<p>{html.escape(_format_value(value))}</p>"
    if isinstance(value, dict):
        if not value:
            return "<p>empty</p>"
        rows = []
        for key in sorted(value, key=str):
            rows.append(
                f"<tr><th>{html.escape(str(key))}</th><td>{_render_node(value[key], depth + 1)}</td></tr>"
            )
        return f"<table>{''.join(rows)}</table>"
    if isinstance(value, (list, tuple)):
        if not value:
            return "<p>empty</p>"
        if all(isinstance(item, dict) for item in value):
            columns: list[str] = []
            for item in value:
                for key in item:
                    if key not in columns:
                        columns.append(str(key))
            header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
            body_rows = []
            for item in value[:200]:
                cells = "".join(
                    f"<td>{html.escape(_format_value(item.get(column))) if not isinstance(item.get(column), (dict, list)) else _render_node(item.get(column), depth + 1)}</td>"
                    for column in columns
                )
                body_rows.append(f"<tr>{cells}</tr>")
            note = ""
            if len(value) > 200:
                note = f"<p>Showing 200 of {len(value)} rows. Full data stays in the JSON export.</p>"
            return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>{note}"
        items = "".join(f"<li>{_render_node(item, depth + 1)}</li>" for item in value[:200])
        return f"<ul>{items}</ul>"
    return html.escape(_format_value(value))


HTML_STYLE = """
:root { color-scheme: light; }
body { margin: 0; font-family: Georgia, 'Times New Roman', serif; background: #f4f8fb; color: #14324a; }
main { max-width: 1080px; margin: 0 auto; padding: 40px 24px 64px; }
header { background: #ffffff; border: 1px solid #cfe3ef; border-radius: 18px; padding: 28px; margin-bottom: 24px; }
h1 { margin: 0 0 8px; font-size: 34px; color: #0b3b5e; }
h2 { color: #0b6e5d; margin-top: 32px; }
p { line-height: 1.6; }
table { border-collapse: collapse; width: 100%; background: #ffffff; margin: 12px 0 20px; }
th, td { border: 1px solid #d7e6f0; padding: 8px 10px; text-align: left; vertical-align: top; font-size: 14px; }
th { background: #eaf4fa; color: #0b3b5e; }
ul { line-height: 1.7; }
footer { color: #4d6b80; font-size: 13px; margin-top: 40px; }
"""


def to_html_text(payload: dict[str, Any], *, title: str = "ForecastProof Report") -> str:
    if not isinstance(payload, dict):
        raise ReportError("HTML report payload must be an object")
    safe_title = html.escape(title)
    sections: list[str] = []
    for key in sorted(payload, key=str):
        heading = html.escape(str(key).replace("_", " ").title())
        sections.append(f"<section><h2>{heading}</h2>{_render_node(clean_number(payload[key]))}</section>")
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{safe_title}</title>\n<style>{HTML_STYLE}</style>\n</head>\n<body>\n<main>\n"
        f"<header><h1>{safe_title}</h1>"
        "<p>Generated locally by ForecastProof. Values are measured from the supplied data. "
        "Synthetic demo data is labelled synthetic wherever it appears.</p></header>\n"
        + "\n".join(sections)
        + "\n<footer>ForecastProof by Sherif Olabode. Light report, no scripts, no external assets.</footer>"
        "\n</main>\n</body>\n</html>\n"
    )


def write_html(payload: dict[str, Any], path: str | Path, *, title: str = "ForecastProof Report") -> Path:
    return atomic_write_text(path, to_html_text(payload, title=title))


def write_report_bundle(payload: dict[str, Any], directory: str | Path, *, stem: str = "report") -> dict[str, str]:
    if not stem or "/" in stem or "\\" in stem or stem in {".", ".."}:
        raise ReportError("report stem must be a plain file name")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": write_json(payload, folder / f"{stem}.json"),
        "html": write_html(payload, folder / f"{stem}.html"),
    }
    rows = metrics_csv_rows(payload)
    if rows:
        paths["csv"] = write_csv(rows, folder / f"{stem}.csv")
    return {key: str(value) for key, value in paths.items()}
