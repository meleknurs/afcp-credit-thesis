"""Check the numeric tables of the thesis document against the aggregated result CSVs.

Reads a .docx, finds every table whose APA-style label is "Table 6.x" or "Table A.x", and checks
that every number of the form d.dd or d.ddd in its data cells (first column excluded) occurs in at
least one of the CSVs that back that table, formatted at the same precision (Python rounding or
half-up rounding). It also checks that a seed count stated in the caption matches the n_seeds
column of the CSVs. Tables not listed in MAP (e.g. the synthesis and hypothesis tables, which
contain no result values) are skipped and reported as such.

Usage:
    python thesis_experiments/v2/check_thesis_tables.py path/to/thesis.docx [--tables DIR]

The script only reports; it does not modify anything. Exit code 1 if any problem is found.
"""
import argparse, json, re, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd
from docx import Document

MAP = {
    "6.1": ["table_6_1_baseline"],
    "6.2": ["table_6_2_hidden_dose", "table_6_1_baseline"],
    "6.3": ["table_6_2_hidden_dose", "table_6_4_scope", "table_6_6_regime", "table_6_10_score"],
    "6.4": ["table_6_4_scope"],
    "A.1": ["table_6_1_baseline"], "A.2": ["table_6_2_hidden_dose"], "A.3": ["table_6_3_stigma_dose"], "A.4": ["table_6_4_scope"],
    "A.5": ["table_6_5_intersection"], "A.6": ["table_6_6_regime"], "A.7": ["table_6_7_siglevel"],
    "A.8": ["table_6_7_samplesize"], "A.9": ["table_6_9_classifier"], "A.10": ["table_6_10_score"],
    "A.11": ["table_6_8_a2"], "A.12": ["table_6_11_groupdef"],
}


def half_up(v, d):
    return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def csv_values(tables_dir, names):
    vals, seeds = set(), set()
    for n in names:
        d = pd.read_csv(Path(tables_dir) / f"{n}.csv")
        if "n_seeds" in d.columns:
            seeds |= set(int(x) for x in d.n_seeds.dropna().unique())
        for col in d.columns:
            if d[col].dtype.kind == "f":
                for v in d[col].dropna():
                    for k in (2, 3):
                        vals.add(f"{v:.{k}f}"); vals.add(half_up(v, k))
                        vals.add(f"{abs(v):.{k}f}"); vals.add(half_up(abs(v), k))
    return vals, seeds


def iter_tables_with_captions(doc):
    """Yield (label, caption_text, table) using document order: the paragraph 'Table X.Y' and the
    italic title paragraph precede each table."""
    body = doc.element.body
    paras = {p._element: p for p in doc.paragraphs}
    tables = {t._element: t for t in doc.tables}
    last_label, last_title = None, ""
    for el in body.iterchildren():
        if el in paras:
            txt = paras[el].text.strip()
            m = re.fullmatch(r"Table ((?:6|A)\.\d+)", txt)
            if m:
                last_label, last_title = m.group(1), ""
            elif last_label and not last_title:
                last_title = txt
        elif el in tables and last_label:
            yield last_label, last_title, tables[el]
            last_label, last_title = None, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docx")
    ap.add_argument("--tables", default=str(Path(__file__).resolve().parents[1] / "results" / "v2" / "tables"))
    a = ap.parse_args()
    doc = Document(a.docx)
    problems, checked, skipped = [], [], []
    for label, title, tbl in iter_tables_with_captions(doc):
        if label not in MAP:
            skipped.append(label); continue
        checked.append(label)
        vals, seeds = csv_values(a.tables, MAP[label])
        for row in tbl.rows[1:]:
            for cell in row.cells[1:]:
                for s in re.findall(r"(?<![\d.])\d\.\d{2,3}(?![\d])", cell.text):
                    if s not in vals:
                        problems.append((label, s, cell.text[:40]))
        m = re.findall(r"(\d+) seeds", title)
        if len(m) == 1 and seeds and int(m[0]) not in seeds:
            problems.append((label, "caption seed count", m[0], sorted(seeds)))
    print(f"{len(checked)} tables checked ({', '.join(checked)}); skipped (no result values): {', '.join(skipped) or '-'}")
    print(f"{len(problems)} problems")
    for p in problems:
        print("  ", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
