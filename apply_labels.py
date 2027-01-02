"""Apply reviewed labels to exact archived FNN rows without running the GUI."""

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import uuid

from monitor_io import DATA, ROOT, atomic, locked

DEFAULT_QUEUE = ROOT / "label_queue.jsonl"


def digest(row):
    return hashlib.sha256(",".join(row).encode()).hexdigest()


def enqueue(path, entry):
    with locked(path):
        rows = read_queue(path)
        rows.append(dict(entry, id=uuid.uuid4().hex, status="queued"))
        write_queue(path, rows)
        return sum(r.get("status") == "queued" for r in rows)


def read_queue(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_queue(path, rows):
    with atomic(path) as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def read_pair(base):
    import numpy as np

    txt, npy = base.with_suffix(".txt"), base.with_suffix(".npy")
    if not txt.exists() and not npy.exists():
        return []
    with txt.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or np.load(npy, allow_pickle=False).tolist() != rows:
        raise ValueError("npy/txt mismatch: " + str(base))
    return rows


def apply_one(entry, directory=DATA, dry=False):
    import numpy as np

    ring, beam, kind = (entry[k] for k in ("ring", "beam_mode", "klass"))
    mode = {"Storage": "Strg", "Tail": "Tail"}[entry["period"]]
    if (
        ring not in ("HER", "LER")
        or beam not in ("WB", "NB")
        or (beam == "NB" and mode == "Tail")
    ):
        raise ValueError("invalid ring/beam")
    opposite = {"Normal": "Abnormal", "Abnormal": "Normal"}[kind]
    cause = entry.get("cause_no") if kind == "Abnormal" else 0
    if type(cause) is not int or cause not in range(3):
        raise ValueError("cause_no required (0–2)")
    suffix = "_Class2_Result_%s_%s" % (mode, beam)
    key = [entry["abort_time"], entry["record"]]
    src = directory / (ring + "_FNN_Abnormal" + suffix)
    with src.with_suffix(".txt").open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        matches = [r for r in reader if r[2:4] == key]
    if len(matches) != 1 or digest(matches[0]) != entry["row_id"]:
        raise ValueError("source missing, changed or ambiguous")
    row = matches[0]
    if (
        len(header) != (26 if mode == "Strg" else 29)
        or header[-1] != "Cause_no"
        or len(row) != len(header)
        or not np.isfinite(np.asarray(row[4:-1], float)).all()
    ):
        raise ValueError("invalid source features")
    row[-1] = "%.2e" % cause
    dest = directory / (ring + "_Manual_" + kind + suffix)
    other = directory / (ring + "_Manual_" + opposite + suffix)
    rows = read_pair(dest) or [header]
    if rows[0] != header:
        raise ValueError("schema mismatch")

    def matching(values):
        return [
            r for r in values[1:] if r[2:4] == key or (r[0], r[3]) == (row[0], row[3])
        ]

    if matching(read_pair(other)):
        raise ValueError("opposite class exists")
    hits = matching(rows)
    if hits == [row]:
        return "duplicate"
    if hits:
        raise ValueError("conflicting existing label")
    if dry:
        return "ready"
    rows.append(row)
    with atomic(dest.with_suffix(".npy"), binary=True) as f:
        np.save(f, np.asarray(rows), allow_pickle=False)
    with atomic(dest.with_suffix(".txt")) as f:
        np.savetxt(f, np.asarray(rows), fmt="%s", delimiter=",")
    if read_pair(dest) != rows:
        raise ValueError("verification failed")
    return "applied"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    path = args.queue.resolve()
    failed = False
    with locked(ROOT / "dashboard_state.json"), locked(path):
        rows = read_queue(path)
        for entry in rows:
            if entry.get("status") != "queued":
                continue
            try:
                result = apply_one(entry, dry=args.dry_run)
            except Exception as exc:
                failed = True
                result = "error: " + str(exc)
            print(entry.get("record"), entry.get("abort_time"), result)
            if not args.dry_run:
                entry.update(
                    status=result, processed_at=datetime.datetime.now().isoformat()
                )
                write_queue(path, rows)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
