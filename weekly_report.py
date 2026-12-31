"""Print the weekly report for every week in data/reviews.csv."""
from datetime import date, timedelta

from reviews import load_reviews, weekly_report


def main() -> None:
    rows = load_reviews()
    days = [date.fromisoformat(row["date"]) for row in rows]
    start = min(days)
    while start <= max(days):
        print(f"\nWeek starting {start}")
        for place, item in enumerate(weekly_report(rows, start.isoformat()), 1):
            print(f"{place}. {item['theme']}: {item['count']} reviews")
            print(f"   Example: {item['example']}")
        start += timedelta(days=7)


if __name__ == "__main__":
    main()
