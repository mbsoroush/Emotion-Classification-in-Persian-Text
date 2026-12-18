"""Reading texts from an uploaded CSV or TXT file, and writing the results as CSV.

Pure Python (no web framework). Nothing is written to disk and nothing is logged.
"""
import csv
import io
from typing import Callable, NamedTuple


class UploadError(Exception):
    """A problem with the uploaded file; errors.py turns it into the common error format."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Row(NamedTuple):
    number: int          # CSV: the data row (the header is not counted); TXT: the line number
    text: str


def _csv_rows(text: str) -> list:
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise UploadError(422, "empty_file", "the file is empty") from None
    names = [name.strip().lower() for name in header]
    if "text" not in names:
        raise UploadError(422, "missing_text_column", "the CSV needs a header row with a column named text")
    index = names.index("text")
    try:
        return [Row(number, record[index] if index < len(record) else "")
                for number, record in enumerate(reader, start=1)]
    except csv.Error:
        raise UploadError(422, "invalid_csv", "the file is not valid CSV (is one text longer than 100,000 characters?)") from None


def parse_rows(data: bytes, filename: str, max_rows: int) -> list:
    name = (filename or "").lower()
    if not name.endswith((".csv", ".txt")):
        raise UploadError(415, "unsupported_file_type", "upload a .csv file with a text column or a .txt file with one text per line")
    try:
        text = data.decode("utf-8-sig")                # utf-8-sig also removes the byte order mark that Excel adds
    except UnicodeDecodeError:
        raise UploadError(422, "invalid_encoding", "the file must be UTF-8 text; save it as UTF-8 and upload it again") from None
    if name.endswith(".csv"):
        rows = _csv_rows(text)
    else:
        rows = [Row(number, line) for number, line in enumerate(text.splitlines(), start=1)]
    if len(rows) > max_rows:
        raise UploadError(422, "too_many_rows", f"the file has {len(rows)} rows; the limit is {max_rows}")
    return rows


def split_rows(rows: list, preprocess: Callable[[str], str], max_chars: int):
    """Rows the model can read, and the (row number, reason) of those that are skipped."""
    usable, skipped = [], []
    for row in rows:
        text = row.text.strip()
        if not text or not preprocess(text).strip():
            skipped.append((row.number, "empty"))
        elif len(text) > max_chars:
            skipped.append((row.number, "too_long"))
        else:
            usable.append(Row(row.number, text))
    return usable, skipped


FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(value: str) -> str:
    """A cell that starts with = + - @ can run as a formula when the CSV is opened in Excel: defuse it."""
    return "'" + value if value.startswith(FORMULA_START) else value


def results_csv(rows: list, results: list, labels: list) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["row", "text", "label", "confidence", "warnings", *labels])
    for row, result in zip(rows, results):
        writer.writerow([row.number, csv_safe(row.text), result["label"], round(result["confidence"], 4),
                         ";".join(result["warnings"]), *[round(result["probabilities"][name], 4) for name in labels]])
    return ("\ufeff" + out.getvalue()).encode("utf-8")        # the byte order mark makes Excel read Persian correctly
