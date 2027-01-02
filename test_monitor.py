"""Offline regression tests. No EPICS, real labels, or production state writes."""

import csv
import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch, MagicMock

import numpy as np
import apply_labels as labels
import monitor_io as io
import state_builder as sb
import singleton

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / name) for name in ("temp_detector", "flow_detector")]
import flow_headless
import temp_batch
import temp_judge

NOW = "2026-01-01 11:00:00"


def sample(hour, pv="L23", mode="Strg"):
    row = ["1"] * (26 if mode == "Strg" else 29)
    row[0] = "20260101000000-20260101%02d0000" % hour
    row[2] = "2026-01-01 %02d:00:00" % hour
    row[3] = "VALCCG:D05_%s:PRES" % pv
    return row


class Monitor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.mock(sb, "ML_DIR", str(self.dir))
        self.mock(sb, "STATUS_FILE", self.dir / "status")
        self.mock(sb, "OUT", self.dir / "out")
        self.mock(sb, "IP_JUDGE_FILE", self.dir / "ip")
        self.mock(sb, "IP_HISTORY_FILE", self.dir / "hist")
        self.mock(sb, "cause_infer", None)
        io.publish(sb.STATUS_FILE, {"LER": {"check_time": NOW, "beam_on": True}})

    def mock(self, obj, key, value):
        m = patch.object(obj, key, value)
        self.addCleanup(m.stop)
        return m.start()

    def source(self, rows, kind="Abnormal", mode="Strg", beam="WB"):
        name = "LER_FNN_%s_Class2_Result_%s_%s.txt" % (kind, mode, beam)
        with (ROOT / "legacy" / name).open() as f:
            header = f.readline()
        with (self.dir / name).open("w") as f:
            f.write(header)
            csv.writer(f).writerows(rows)

    def test_distinct_cards_and_duplicate_fill(self):
        self.source(
            [sample(h, pv) for pv in ("L23", "L24", "L26") for h in (9, 10, 11, 11)]
        )
        cards = sb.build_state()["anomalies"]
        self.assertEqual(len({a["id"] for a in cards}), 3)
        self.assertEqual([a["count"] for a in cards], [3] * 3)

    def test_eight_normal(self):
        self.source([sample(h) for h in range(1, 4)])
        self.source([sample(h) for h in range(4, 12)], "Normal")
        state = sb.build_state()
        self.assertEqual(state["anomalies"], [])
        self.assertEqual(state["rings"]["LER"]["current_mA"], 1)

    def test_nb_isolated(self):
        self.source([sample(h) for h in range(4, 12)])
        self.source([sample(h) for h in range(9, 12)], beam="NB")
        io.publish(sb.STATUS_FILE, {"LER": {"check_time": NOW, "beam_on": False}})
        (card,) = sb.build_state()["anomalies"]
        self.assertEqual((card["count"], card["beam_mode"]), (3, "NB"))

    def test_no_status_no_archive(self):
        io.publish(sb.STATUS_FILE, {})
        self.mock(sb, "ML_DIR", str(ROOT / "legacy"))
        self.assertEqual(sb.build_state()["anomalies"], [])

    def test_label_formats(self):
        for mode, beam in [("Strg", "WB"), ("Strg", "NB"), ("Tail", "WB")]:
            rows = [sample(h, mode=mode) for h in (9, 10)]
            self.source(rows, mode=mode, beam=beam)
            for kind, row in zip(("Normal", "Abnormal"), rows):
                with self.subTest(mode=mode, beam=beam, kind=kind):
                    entry = dict(
                        ring="LER",
                        beam_mode=beam,
                        klass=kind,
                        cause_no=2,
                        period="Storage" if mode == "Strg" else "Tail",
                        abort_time=row[2],
                        record=row[3],
                        row_id=labels.digest(row),
                    )

                    def apply(**changes):
                        return labels.apply_one(dict(entry, **changes), self.dir)

                    self.assertEqual(apply(), "applied")
                    out = self.dir / (
                        "LER_Manual_%s_Class2_Result_%s_%s" % (kind, mode, beam)
                    )
                    saved = labels.read_pair(out)[1]
                    self.assertEqual(saved[:-1], row[:-1])
                    self.assertEqual(float(saved[-1]), 2 if kind == "Abnormal" else 0)
                    self.assertEqual(apply(), "duplicate")
                    with self.assertRaises(ValueError):
                        apply(klass="Normal" if kind == "Abnormal" else "Abnormal")
                    with self.assertRaises(ValueError):
                        apply(row_id="stale")
                    if kind == "Abnormal":
                        with self.assertRaises(ValueError):
                            apply(cause_no=None)

    def test_queue(self):
        path = self.dir / "queue"
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda i: labels.enqueue(path, {"record": i}), range(30)))
        rows = labels.read_queue(path)
        self.assertEqual(len({r["id"] for r in rows}), 30)
        self.assertEqual({r["record"] for r in rows}, set(range(30)))

    def test_atomic_failure(self):
        io.publish(sb.OUT, {"v": 1})
        with self.assertRaises(ValueError):
            io.publish(sb.OUT, {"v": float("nan")})
        self.assertEqual(json.loads(sb.OUT.read_text()), {"v": 1})

    def test_singleton(self):
        path = self.dir / "pid"
        singleton.acquire(path)
        try:
            with self.assertRaises(singleton.AlreadyRunning):
                singleton.acquire(path)
        finally:
            singleton.release(path)

    def test_temperature(self):
        for vals in ([], [None] * 100, [float("nan")] * 5):
            data = {"pv": {"series": list(enumerate(vals))}}
            self.assertEqual(temp_batch.judge_all(data, [], {})[1]["n_judged"], 0)
            self.assertIsNone(temp_judge.judge_sensor(vals)["severity"])

    def test_flow(self):
        for n, stopped in ((0, True), (29, False), (30, False)):
            data = {
                "pv": dict(
                    section="D01",
                    tag="x",
                    sensor_id="x",
                    series=list(enumerate([100] * n)),
                )
            }
            with patch.object(
                flow_headless.flow_fetch, "fetch_history", return_value=data
            ):
                out = flow_headless.run_once(out_path=str(self.dir / "flow"))
            self.assertEqual(out["archiver_stopped"], stopped)
            self.assertEqual(out["stats"]["n_judged"], int(n == 30))
        with patch.object(flow_headless.flow_fetch, "fetch_history", return_value={}):
            self.assertIn(
                "error", flow_headless.run_once(out_path=str(self.dir / "flow"))
            )

    def test_ccg_inventory(self):
        for ring in ("LER", "HER"):
            with (ROOT / "pv_info" / (ring + "_CCG_PV.csv")).open(
                encoding="utf-8-sig"
            ) as f:
                records = [r[0] for r in list(csv.reader(f))[1:] if r and r[0]]
            shell = [
                pv
                for path in (ROOT / "legacy").glob(ring + "D*CCG.sh")
                for line in path.read_text().splitlines()
                if not line.lstrip().startswith("#")
                for pv in re.findall(r"VA[LH]CCG:[^,\s]+:PRES", line)
            ]
            self.assertCountEqual(records, shell)

    def detector(self):
        fake = MagicMock()
        mods = {
            "Anomaly_Detection_112p": fake,
            "tkinter": MagicMock(),
            "tkinter.messagebox": MagicMock(),
            "matplotlib": MagicMock(),
        }
        cwd, path = os.getcwd(), sys.path[:]
        try:
            with patch.dict(sys.modules, mods), patch.object(
                io, "DATA", self.dir
            ), patch.dict(os.environ):
                dh = importlib.import_module("detector_headless")
        finally:
            os.chdir(cwd)
            sys.path[:] = path
        dh.STATUS_FILE = sb.STATUS_FILE
        return dh

    def test_storage_failure(self):
        dh = self.detector()
        dh.det.Define_Date_Range.return_value = (0, "archive offline")
        dh._run_ring("LER", "2026-01-10 00:00:00")
        st = sb.load_status()["LER"]
        self.assertEqual(st["check_time"], NOW)
        self.assertIn("archive offline", st["error"])

    def test_tail_failure(self):
        dh = self.detector()
        self.source([sample(11)])
        dh.det.Define_Date_Range.return_value = (0, "none")
        for f in ("Get_Fit_STD_Strg", "Get_Fit_CHK_Strg", "Get_DIF_Strg"):
            getattr(dh.det, f).return_value = ("", "none")
        dh.det.Get_Fit_STD_Tail.return_value = ("", "bad tail")
        dh.det.Get_Fit_STD_Tail.__name__ = "Get_Fit_STD_Tail"
        io.publish(sb.STATUS_FILE, {})
        dh._run_ring("LER", NOW)
        st = sb.load_status()["LER"]
        self.assertEqual(st["check_time"], NOW)
        self.assertEqual(st["tail_status"], "failed")
        dh.det.Find_Abnormal_Tail.assert_not_called()

    def test_ip_missing(self):
        dh = self.detector()
        dh.IP_MODELS_FILE = sb.STATUS_FILE
        dh.IP_JUDGE_COUNTS_FILE = self.dir / "counts"
        dh.IP_JUDGE_HISTORY_FILE = sb.IP_HISTORY_FILE
        dh.IP_JUDGE_STATE_FILE = sb.IP_JUDGE_FILE
        ip = MagicMock()
        ip._json_default = lambda o: o.item()
        for pv in ("p", "other", "p"):
            ip.judge.side_effect = [
                dict(ring="LER", pumps=[dict(pv=pv, severity=np.int64(3))]),
                RuntimeError("missing HER"),
            ]
            with patch.dict(sys.modules, {"ip_judge": ip}):
                dh.run_ip_judge()
        self.assertEqual(json.loads(dh.IP_JUDGE_COUNTS_FILE.read_text())["LER"]["p"], 2)
        self.assertEqual(sb.build_state()["ip_health"]["HER"]["error"], "missing HER")

    def test_replay_snapshot(self):
        self.mock(sb, "ML_DIR", str(ROOT / "legacy"))
        io.publish(
            sb.STATUS_FILE,
            {
                r: dict(
                    beam_on=True,
                    check_time="2024-07-01 08:54:10",
                    tail_time="2024-07-01 08:54:10",
                )
                for r in ("LER", "HER")
            },
        )
        cards = sb.build_state()["anomalies"]
        self.assertTrue(cards)
        self.assertEqual(len(cards), len({a["id"] for a in cards}))
        self.assertTrue(all(3 <= a["count"] <= 8 for a in cards))

    def test_queue_apply_while_appending(self):
        path = self.dir / "queue"
        labels.enqueue(path, {"record": "A"})

        def fake(entry, dry):
            self.assertEqual(entry["record"], "A")
            self.future = pool.submit(labels.enqueue, path, {"record": "B"})
            return "applied"

        with ThreadPoolExecutor(1) as pool, patch.object(
            labels, "ROOT", self.dir
        ), patch.object(labels, "apply_one", fake):
            self.assertEqual(labels.main(["--queue", str(path)]), 0)
        self.future.result()
        self.assertEqual(
            [r["status"] for r in labels.read_queue(path)], ["applied", "queued"]
        )

    def test_missing_metadata_fails(self):
        path = self.dir / "queue"
        labels.enqueue(path, {"record": "old"})
        with patch.object(labels, "ROOT", self.dir):
            self.assertEqual(labels.main(["--queue", str(path), "--dry-run"]), 1)
            self.assertEqual(labels.read_queue(path)[0]["status"], "queued")
            self.assertEqual(labels.main(["--queue", str(path)]), 1)
            self.assertTrue(labels.read_queue(path)[0]["status"].startswith("error"))

    def test_watch_reserves_once(self):
        dh = self.detector()
        with patch.dict(sys.modules, {"epics": MagicMock()}), patch.object(
            dh.time, "sleep", side_effect=[None, None, KeyboardInterrupt]
        ), patch.object(dh, "log_resource_usage"), patch.object(
            dh.threading, "Thread"
        ), patch.object(
            dh.threading, "Timer"
        ) as timer:
            dh.watch_aborts()
        self.assertEqual(timer.call_count, 4)
        self.assertEqual(timer.return_value.cancel.call_count, 4)

    def test_dashboard_validation(self):
        import dashboard

        self.mock(dashboard, "STATE_FILE", str(sb.OUT))
        self.source([sample(h) for h in (9, 10, 11)])
        sb.main()
        card = json.loads(sb.OUT.read_text())["anomalies"][0]
        with patch.dict(os.environ, {"RECORD_RAW_DEMO": ""}):
            self.assertTrue(dashboard.valid_label(dict(card, klass="Normal")))
            self.assertFalse(dashboard.valid_label(dict(card, abort_time="old")))
        with patch.dict(os.environ, {"RECORD_RAW_DEMO": "1"}):
            self.assertFalse(dashboard.valid_label(card))


if __name__ == "__main__":
    unittest.main()
