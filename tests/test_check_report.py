from check_report import REPORT, check, matches


def test_matching_rules():
    values = [0.921412, 0.443057, 4.0, -0.698547]
    assert matches("0.921", values) and matches("44.3%", values)
    assert matches("-0.70", values) and matches("4", values)
    assert not matches("0.922", values) and not matches("1", values)


def test_report_numbers_are_sourced():
    count, problems = check(REPORT.read_text(encoding="utf-8"))
    assert count > 100 and not problems, problems


def test_planted_wrong_number_is_caught():
    text = REPORT.read_text(encoding="utf-8")
    assert "| accuracy | 0.921 |" in text
    _, problems = check(text.replace("| accuracy | 0.921 |", "| accuracy | 0.968 |"))
    assert any("0.968" in p for p in problems)
