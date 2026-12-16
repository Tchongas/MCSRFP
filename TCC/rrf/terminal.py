import json
import re
from typing import Any, Sequence


CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(value: Any) -> str:
    return CONTROL.sub(" ", str(value))


def table(title: str, columns: Sequence[str], rows: Sequence[Sequence[Any]], no_color: bool = False) -> None:
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.text import Text
    except ImportError:
        print(title)
        print(" | ".join(columns))
        for row in rows:
            print(" | ".join(clean(cell) for cell in row))
        return
    output = Table(title=title, header_style="bold cyan", expand=True, show_lines=False)
    for column in columns:
        output.add_column(column)
    for row in rows:
        output.add_row(*(Text(clean(cell)) for cell in row))
    Console(no_color=no_color, highlight=False).print(output)


def details(title: str, data: dict[str, Any], no_color: bool = False) -> None:
    table(title, ("Field", "Value"), [(key, json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value)
                                      for key, value in data.items()], no_color)
