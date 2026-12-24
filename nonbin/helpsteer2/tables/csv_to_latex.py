#!/usr/bin/env python3
"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Convert a CSV-format file that make_tables.py generated into LaTeX tables.

Usage::

```
    python csv_to_latex.py [input.csv] [output.tex]
```

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from __future__ import annotations

import csv
import io
import sys
from dataclasses import dataclass, field
from hashlib import sha256


@dataclass
class Section:
    """
    Stores the caption, header, and rows of a table.

    Attributes
    ----------
    caption : str
        LaTeX source for the caption
    header : list of str
        list of LaTeX sources for the header
    rows : list of lists of str
        lists of columns for the rows; each column contains LaTeX source
    """

    caption: str
    header: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)


def parse_sections(text: str) -> list[Section]:
    """
    Fill a list of Section objects with relevant information from the CSV text.

    Parameters
    ----------
    text : str
        text from a CSV file

    Returns
    -------
    list of Sections
        Sections filled from the text
    """
    sections: list[Section] = []
    current: Section | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\n")
        if not line.strip():
            continue
        if line.lstrip().startswith('"#'):
            caption = line.lstrip().lstrip('"').lstrip("#").rstrip('"').strip()
            current = Section(caption=caption)
            sections.append(current)
            continue
        if current is None:
            current = Section(caption="")
            sections.append(current)
        fields = next(csv.reader(io.StringIO(line)))
        # The header always comes first, with rows of data later....
        if not current.header:
            current.header = fields
        else:
            current.rows.append(fields)
    return sections


def section_to_latex(section: Section) -> str:
    """
    Render a Section as a LaTeX table float containing a tabular environment.

    Parameters
    ----------
    section : Section
        Section object to convert into LaTeX source

    Returns
    -------
    str
        LaTeX source corresponding to the input section
    """
    ncols = len(section.header)
    col_spec = "c" * ncols
    header_cells = ["" if col is None else col for col in section.header]

    # Start the table.
    lines = [
        r"\begin{table}",
        r"\centering",
        rf"\begin{{tabular}}{{{col_spec}}}",
    ]
    # Handle a header starting with "Attribute", adding vspace above the table.
    if "ttribute" in header_cells[0]:
        lines = [lines[0]] + [r"\vspace{.15in}"] + lines[1:]
    # Handle a header for a table whose caption includes "Prevalence"; this is
    # the only table for which the header contains only the names of models.
    if "revalence" in section.caption:
        lines.append(
            r"\parbox[b]{39pt}{\centering "
            + r"} & \parbox[b]{39pt}{\centering ".join(header_cells)
            + r"} \\\hline"
        )
    # Handle all other headers.
    else:
        lines.append(
            r"} & \parbox[b]{39pt}{\centering ".join(header_cells)
            + r"} \\\hline"
        )
        initial = lines[-1].find("}")
        lines[-1] = (
            lines[-1][:initial] + lines[-1][(initial + 1) :]  # noqa: E203
        )
    # Adjust the header for the first table, as a cell there needs more room.
    if r"$d(R,Q)$" in header_cells[0]:
        overfull = lines[-1].find("39")
        lines[-1] = (
            lines[-1][:overfull]
            + "42"
            + lines[-1][(overfull + 2) :]  # noqa: E203
        )
    # Form the lines for all rows of the table below the header.
    for row in section.rows:
        padded = row + [""] * (ncols - len(row))
        cells = list(padded[:ncols])
        lines.append(" & ".join(cells) + r" \\")
    # Label the table with a hash that is likely to be unique (assuming that
    # the captions are different for different tables).
    hashed = (
        int(sha256(section.caption.encode("utf-8")).hexdigest(), 16) % 10**8
    )
    lines += [
        r"\end{tabular}",
        rf"\caption{{{section.caption}}}",
        rf"\label{{{hashed}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def build_document(sections: list[Section]) -> str:
    """
    Convert a list of Sections into LaTeX source for the associated tables.

    Parameters
    ----------
    sections : list of Sections
        Section objects to convert into LaTeX source

    Returns
    -------
    str
        LaTeX source for the tables from sections
    """
    parts = [section_to_latex(s) for s in sections]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    # Read the name (including filepaths, if any) for the input file.
    in_path = sys.argv[1] if len(sys.argv) > 1 else "tables.csv"
    # Read the name (including filepaths, if any) for the output file.
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    else:
        out_path = in_path.rsplit(".", 1)[0] + ".tex"

    # Read the input file into a text string.
    with open(in_path, encoding="utf-8") as f:
        text = f.read()

    # Start parsing at the first set of double quotation marks and hashtag.
    text = text[text.find('"#') :]  # noqa: E203
    sections = parse_sections(text)
    # Assemble the LaTeX source from the sections.
    document = build_document(sections)

    # Write the output file to disk.
    with open(out_path, "w", encoding="utf-8") as f:
        # Write out the copyright header.
        f.write("%\n")
        f.write("% Copyright (c) Meta Platforms, Inc. and affiliates.\n")
        f.write("%\n")
        f.write(
            "% This source code is licensed under the MIT license "
            + "found in the LICENSE file\n"
        )
        f.write("% in the root directory of this source tree.\n")
        f.write("%\n\n")
        f.write(document)
    print(f"Wrote {len(sections)} LaTeX table(s) to {out_path}")
