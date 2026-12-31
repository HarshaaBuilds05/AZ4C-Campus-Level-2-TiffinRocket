"""Edge cases of the weekly report. Labels are given, so no model is involved."""
from reviews import weekly_report


def review(day: int, theme: str, text: str) -> dict:
    return {"date": f"2026-10-{day:02d}", "theme": theme, "sentiment": "negative", "text": text}


def test_tie_is_alphabetical():
    got = weekly_report([review(5, "price", "p"), review(5, "cold_food", "c")], "2026-10-05")
    assert [item["theme"] for item in got] == ["cold_food", "price"]


def test_week_includes_day_seven_only():
    got = weekly_report([review(11, "price", "in"), review(12, "price", "out")], "2026-10-05")
    assert got == [{"theme": "price", "count": 1, "example": "in"}]


def test_at_most_three_themes():
    themes = ["price", "cold_food", "app_issue", "rude_staff"]
    got = weekly_report([review(5, theme, theme) for theme in themes], "2026-10-05")
    assert len(got) == 3


def test_empty_week():
    assert weekly_report([], "2026-10-05") == []
