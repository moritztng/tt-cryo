"""Pure-Python reader and writer for RELION STAR files (v3.0 and v3.1+/v5.0).

Supports multiple ``data_<name>`` blocks, key-value blocks, and ``loop_`` tables
with ``_rln* #N`` column headers, comments, and quoted string values.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StarBlock:
    """One ``data_<name>`` block in a STAR file."""

    name: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    values: dict[str, Any] = field(default_factory=dict)

    @property
    def is_loop(self) -> bool:
        return bool(self.columns)

    def __len__(self) -> int:
        return len(self.rows) if self.columns else len(self.values)


def _coerce(token: str) -> Any:
    """Parse an unquoted STAR scalar into int, float, or str."""
    if not token:
        return token
    try:
        return int(token)
    except ValueError:
        pass
    try:
        val = float(token)
        # Keep non-finite tokens like 'inf'/'nan' as strings if they look textual
        if token.lower() in ("inf", "-inf", "+inf", "nan", "-nan", "+nan"):
            return token
        return val
    except ValueError:
        return token


def _strip_comment(line: str) -> str:
    """Strip inline '#' comments outside quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _tokenize(line: str) -> list[tuple[str, bool]]:
    """Split a STAR line into (token, was_quoted) pairs."""
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    # Track whether each token was quoted by scanning raw tokens with non-posix split
    raw_lexer = shlex.shlex(line, posix=False)
    raw_lexer.whitespace_split = True
    raw_lexer.commenters = "#"
    tokens: list[tuple[str, bool]] = []
    for raw in raw_lexer:
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
            tokens.append((raw[1:-1], True))
        else:
            tokens.append((raw, False))
    return tokens


def read_star(path: str | Path) -> dict[str, StarBlock]:
    """Read a RELION STAR file and return ``{block_name: StarBlock}``."""
    text = Path(path).read_text(encoding="utf-8")
    blocks: dict[str, StarBlock] = {}
    current: StarBlock | None = None
    in_loop = False
    reading_headers = False

    for raw_line in text.splitlines():
        line = _strip_comment(raw_line).strip()
        if not line:
            if in_loop and not reading_headers:
                in_loop = False
            continue

        if line.startswith("data_"):
            name = line[len("data_") :].strip()
            current = StarBlock(name=name)
            blocks[name] = current
            in_loop = False
            reading_headers = False
            continue

        if current is None:
            current = StarBlock(name="")
            blocks[""] = current

        if line == "loop_":
            in_loop = True
            reading_headers = True
            continue

        if in_loop and line.startswith("_"):
            col_name = line.split()[0]
            current.columns.append(col_name)
            reading_headers = True
            continue

        if in_loop:
            reading_headers = False
            toks = _tokenize(line)
            if len(toks) != len(current.columns):
                raise ValueError(
                    f"STAR block '{current.name}' expected {len(current.columns)} columns, "
                    f"got {len(toks)} in line: {raw_line!r}"
                )
            row = {
                col: (tok if quoted else _coerce(tok))
                for col, (tok, quoted) in zip(current.columns, toks)
            }
            current.rows.append(row)
            continue

        if line.startswith("_"):
            toks = _tokenize(line)
            if len(toks) >= 2:
                key = toks[0][0]
                val_tok, quoted = toks[1]
                current.values[key] = val_tok if quoted else _coerce(val_tok)

    return blocks


def _format_value(val: Any) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.6f}"
    text = str(val)
    if not text or any(ch.isspace() or ch in ("#", "'", '"') for ch in text):
        escaped = text.replace('"', '\\"')
        return f'"{escaped}"'
    return text


def write_star(path: str | Path, blocks: dict[str, StarBlock] | list[StarBlock]) -> Path:
    """Write one or more ``StarBlock`` objects to a RELION-compatible STAR file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    block_list = list(blocks.values()) if isinstance(blocks, dict) else list(blocks)

    lines: list[str] = []
    for block in block_list:
        lines.append(f"data_{block.name}")
        lines.append("")
        if block.values:
            for key, val in block.values.items():
                lines.append(f"{key} {_format_value(val)}")
            lines.append("")
        if block.columns:
            lines.append("loop_")
            for idx, col in enumerate(block.columns, start=1):
                lines.append(f"{col} #{idx}")
            for row in block.rows:
                vals = [_format_value(row[col]) for col in block.columns]
                lines.append(" ".join(vals))
            lines.append("")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path
