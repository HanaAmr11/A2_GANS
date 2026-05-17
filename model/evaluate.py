import argparse
import re
from datetime import date
from pathlib import Path

DAY_TO_WEEKDAY = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4, "SAT": 5, "SUN": 6}
MONTH_TO_NUM = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}


def is_leap_year(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def parse_output_line(line: str):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    tokens = re.findall(r"\[([^\]]+)\]", " ".join(parts[:4]))
    if len(tokens) != 4:
        return None
    d, m, y = map(int, parts[4].split("-"))
    return tokens[0], tokens[1], tokens[2] == "True", int(tokens[3]), d, m, y


def valid(row) -> bool:
    day_token, month_token, leap_required, decade, d, m, y = row
    try:
        dt = date(y, m, d)
    except ValueError:
        return False
    return (
        1800 <= y <= 2200
        and m == MONTH_TO_NUM[month_token]
        and dt.weekday() == DAY_TO_WEEKDAY[day_token]
        and is_leap_year(y) == leap_required
        and y // 10 == decade
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated date outputs.")
    parser.add_argument("-p", "--predictions", required=True, help="Output file from predict.py")
    args = parser.parse_args()
    rows = []
    bad = []
    for i, line in enumerate(Path(args.predictions).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parsed = parse_output_line(line)
        if parsed is None or not valid(parsed):
            bad.append((i, line))
        rows.append(line)
    total = len(rows)
    good = total - len(bad)
    print(f"Total: {total}")
    print(f"Valid: {good}")
    print(f"Constraint pass rate: {good / total if total else 0:.4f}")
    if bad[:10]:
        print("First invalid rows:")
        for i, line in bad[:10]:
            print(f"{i}: {line}")


if __name__ == "__main__":
    main()
