"""File-reading tests: pure Python, no web framework and no model weights."""
import pytest

from app.batchfile import Row, UploadError, csv_safe, parse_rows, results_csv, split_rows


def parse(content, name="texts.csv", max_rows=10):
    return parse_rows(content.encode("utf-8"), name, max_rows)


def test_csv_uses_the_text_column_and_counts_data_rows():
    assert parse("id,Text\n1,سلام\n2,خداحافظ\n") == [Row(1, "سلام"), Row(2, "خداحافظ")]


def test_csv_with_the_byte_order_mark_that_excel_adds():
    assert parse("\ufefftext\nسلام\n") == [Row(1, "سلام")]


def test_csv_text_with_a_comma_in_quotes():
    assert parse('text\n"سلام, دنیا"\n') == [Row(1, "سلام, دنیا")]


def test_txt_has_one_text_per_line_and_keeps_line_numbers():
    assert parse("سلام\n\nخداحافظ\n", "texts.txt") == [Row(1, "سلام"), Row(2, ""), Row(3, "خداحافظ")]


@pytest.mark.parametrize("content, name, code, status", [
    (b"text\n", "notes.pdf", "unsupported_file_type", 415),
    (b"id\n1\n", "a.csv", "missing_text_column", 422),
    (b"", "a.csv", "empty_file", 422),
    (b"\xff\xfe\x00bad", "a.txt", "invalid_encoding", 422),
])
def test_file_problems_have_a_code_and_a_status(content, name, code, status):
    with pytest.raises(UploadError) as info:
        parse_rows(content, name, 10)
    assert info.value.code == code and info.value.status == status


def test_too_many_rows():
    with pytest.raises(UploadError) as info:
        parse("text\n" + "سلام\n" * 11)
    assert info.value.code == "too_many_rows"


def test_split_rows_skips_empty_and_too_long_rows():
    rows = [Row(1, " سلام "), Row(2, "   "), Row(3, "http://x.y"), Row(4, "ا" * 11)]
    usable, skipped = split_rows(rows, lambda text: text.replace("http://x.y", ""), max_chars=10)
    assert usable == [Row(1, "سلام")] and skipped == [(2, "empty"), (3, "empty"), (4, "too_long")]


def test_csv_safe_defuses_formulas_only():
    assert csv_safe("=SUM(A1)") == "'=SUM(A1)" and csv_safe("-5") == "'-5" and csv_safe("@x") == "'@x"
    assert csv_safe("سلام") == "سلام" and csv_safe("") == ""


def test_results_csv_has_a_byte_order_mark_a_header_and_safe_text():
    rows = [Row(1, "=1+1"), Row(2, "سلام")]
    results = [
        {"label": "HAPPY", "confidence": 0.93456, "probabilities": {"HAPPY": 0.93456, "SAD": 0.06544}, "warnings": []},
        {"label": "SAD", "confidence": 0.9, "probabilities": {"HAPPY": 0.1, "SAD": 0.9}, "warnings": ["truncated"]},
    ]
    data = results_csv(rows, results, ["HAPPY", "SAD"])
    assert data.startswith(b"\xef\xbb\xbf")
    lines = data.decode("utf-8-sig").splitlines()
    assert lines[0] == "row,text,label,confidence,warnings,HAPPY,SAD"
    assert lines[1] == "1,'=1+1,HAPPY,0.9346,,0.9346,0.0654"
    assert lines[2].startswith("2,سلام,SAD,") and "truncated" in lines[2]
