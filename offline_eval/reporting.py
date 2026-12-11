"""Small formatting helpers shared by the Markdown/LaTeX writers."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Sequence


def fmt(value: Any, digits: int = 2, dash: str = "--") -> str:
    if value is None:
        return dash
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return dash
    return f"{number:.{digits}f}"


def fmt_pp(value: Any, digits: int = 2, dash: str = "--") -> str:
    """Format a fraction as a percentage-point number."""
    if value is None:
        return dash
    try:
        return fmt(100.0 * float(value), digits=digits, dash=dash)
    except (TypeError, ValueError):
        return dash


def fmt_int(value: Any, dash: str = "--") -> str:
    if value is None:
        return dash
    try:
        return str(int(round(float(value))))
    except (TypeError, ValueError):
        return str(value)


def pct_bound(bound: Any, digits: int = 2, dash: str = "--") -> str:
    """Format a CFF-bound tuple (low, high) as percentage points."""
    if not bound or len(bound) != 2 or bound[0] is None or bound[1] is None:
        return dash
    return f"[{100.0 * bound[0]:.{digits}f}, {100.0 * bound[1]:.{digits}f}]"


_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_escape(text: Any) -> str:
    out = str(text)
    for char, replacement in _ESCAPES.items():
        out = out.replace(char, replacement)
    return out


def latex_table(
    columns: Sequence[Mapping[str, Any]],
    rows: Iterable[Mapping[str, Any]],
    *,
    caption: str,
    label: str,
    colspec: str = "",
    size: str = "small",
    note: str = "",
    placement: str = "t",
) -> str:
    """Render a booktabs LaTeX table.

    ``columns`` entries: {header, key, align ("l"/"r"/"c"), fmt (callable)}.
    """
    spec = colspec or "".join(str(column.get("align", "r")) for column in columns)
    lines = [
        f"\\begin{{table}}[{placement}]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\{size}",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(str(column["header"]) for column in columns) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(str(column["key"]))
            formatter = column.get("fmt")
            if formatter is not None:
                value = formatter(value)
            cells.append(latex_escape(value))
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    if note:
        lines.append(f"\\par\\footnotesize {note}")
    lines.extend(["\\end{table}", ""])
    return "\n".join(lines)


def markdown_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[Any]],
    *,
    aligns: Sequence[str] | None = None,
) -> str:
    align_marks = {"l": "---", "r": "---:", "c": ":---:"}
    aligns = list(aligns or ["l"] * len(headers))
    lines = [
        "| " + " | ".join(str(head) for head in headers) + " |",
        "| " + " | ".join(align_marks.get(align, "---") for align in aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join("" if value is None else str(value) for value in row) + " |")
    return "\n".join(lines)


def write_lines(path: Any, text: str) -> None:
    from .jsonio import write_text_atomic

    write_text_atomic(path, text if text.endswith("\n") else text + "\n")
