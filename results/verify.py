"""Recalculate the published aggregates from sanitized task counters."""
import csv
from pathlib import Path

expected = {
    ("development", "E3"): (10, 8, 108, 0, 10, 10, 2, 797802),
    ("validation", "E0"): (3, 3, 31, 7, 0, 0, 0, 224943),
    ("validation", "E3"): (3, 3, 44, 0, 4, 6, 1, 327277),
}
with Path(__file__).with_name("tasks.csv").open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 16
fields = "reward decisions violations read_repairs text_repairs retries tokens".split()
for group, reference in expected.items():
    sample = [r for r in rows if (r["split"], r["arm"]) == group]
    ids = {int(r["task"]) for r in sample}
    assert len(ids) == len(sample)
    if group[0] == "validation":
        assert ids == {12, 35, 84}
    else:
        assert ids.isdisjoint({12, 35, 84})
    totals = (len(sample), *(sum(int(r[k]) for r in sample) for k in fields))
    assert totals == reference, (group, totals)
    print(*group, f"success {totals[1]}/{totals[0]}, violations {totals[3]}/{totals[2]}, "
          f"repairs {totals[4]+totals[5]}, retries {totals[6]}, tokens {totals[7]:,}")
