"""Unit and HTTP integration tests for spire.web_dashboard (stdlib only)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[1]
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from spire.web_dashboard import data as D
from spire.web_dashboard import process_mgr as P
from spire.web_dashboard.server import create_server

SAMPLE_DISTILL_LOG = """\
Warm-started unified student from IRONCLAD-S49-v41954-ema.pt: 217 exact tensors, 0 zero-extended tensors (19.43M params)
Loaded teacher IRONCLAD    : IRONCLAD-S49-v41954-ema.pt (ntabs=27, ver=41954)
Loaded teacher SILENT      : SILENT-S35v3-v133333-ema.pt (ntabs=20, ver=133333)
Loaded teacher DEFECT      : DEFECT-S48-v31332-ema.pt (ntabs=21, ver=31332)
Loaded teacher REGENT      : REGENT-S58-v8515-ema.pt (ntabs=27, ver=8515)
Loaded teacher NECROBINDER : NECROBINDER-S50-v43692-ema.pt (ntabs=27, ver=43692)
Resumed ../checkpoints/coop/coop_multichar_v2_stage1.pt at iter 501 (129850 samples seen)
iter  510/800 (pT=0.46,lr=8.4e-05): loss=0.1881 kl=0.0834 hl=0.0897 vmse=0.00130 ag=83.2% [DE:84 IR:88 NE:90 RE:76 SI:75] ep=0 rb=2600 | 111 samp/s
iter  560/800 (pT=0.41,lr=6.9e-05): loss=0.1937 kl=0.1264 hl=0.0438 vmse=0.00087 ag=78.9% [DE:80 IR:85 NE:78 RE:80 SI:76] ep=9(W=1,fl=24.9) rb=15000 | 81 samp/s
"""


def _make_fake_repo(root: Path) -> Path:
    (root / "runs" / "test-run").mkdir(parents=True)
    (root / "py" / "configs" / "runs").mkdir(parents=True)
    (root / "py" / "configs" / "hosts").mkdir(parents=True)
    (root / "checkpoints" / "coop").mkdir(parents=True)

    # Active distill log (including normal + CRLF-suffixed filename test)
    (root / "runs" / "distill_test_20261225.log").write_text(SAMPLE_DISTILL_LOG, encoding="utf-8")

    # Config
    cfg = {
        "run_name": "test-run",
        "topology": "threads",
        "model": {"preset": "19m", "value_bins": 51},
        "ppo": {"lr": 1.5e-5, "minibatch": 4096},
        "actor": {"actors": 1, "reset_flags": 15131},
        "hosts": {"envs_per_actor": 8, "real_config": "configs/hosts/linux_wsl.toml"},
        "learner": {"iteration_samples": 16384},
        "metrics_interval_s": 30.0,
    }
    (root / "py" / "configs" / "runs" / "test_run.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "runs" / "test-run" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "py" / "configs" / "hosts" / "linux_wsl.toml").write_text("command = []\n", encoding="utf-8")

    # Sampling
    (root / "runs" / "test-run" / "sampling.json").write_text(
        json.dumps({"lineups": [["IRONCLAD", 0.5], ["SILENT", 0.5]], "ascensions": [[10, 1.0]]}),
        encoding="utf-8",
    )

    # Metrics JSONL designed to trigger several alarm rules cleanly
    metrics_lines = [
        {"kind": "event", "t": 1000.0, "elapsed": 0.1, "what": "start", "topology": "threads"},
        {
            "kind": "train", "t": 1030.0, "elapsed": 30.0, "decisions": 5000, "updates": 5, "version": 5,
            "decisions_per_s": 120.0, "games_per_hour": 10.0, "games": 20, "envs_alive": 8,
            "throttled_frac": 0.35, "backlog_samples": 2000,
            "stage_us": {"wait": 5000.0, "infer": 1200.0, "encode": 40.0, "python": 1240.0},
            "infer_ms_p50": 10.0, "infer_ms_p99": 25.0, "host_latency_ms_p50": 12.0,
            "host_latency_ms_p99": 80.0, "actor_latency_ms_p99": 90.0,
            "counts": {"aborted": 0, "lost": 0, "error": 1, "overflow": 0, "errors": 2, "timeouts": 0, "crashes": 0, "actor_restarts": 0},
            "sampling": {"version": 1, "source": "sampling.json", "lineups": [["IRONCLAD", 0.5], ["SILENT", 0.5]]},
            "outcomes": {
                "IRONCLAD|A10": {
                    "n": 10, "wins": 6, "win_rate": 0.6, "lo": 0.31, "hi": 0.83,
                    "mean_floor": 35.0, "total_finished": 10, "decision_share": 0.55,
                    "death_floor": {"12": 2, "30": 2}, "top_killers": [["Lagavulin", 2], ["Hexaghost", 2]],
                    "failures": {},
                }
            },
        },
        *[
            {
                "kind": "learner", "t": 1030.0 + i, "elapsed": 30.0 + i, "updates": i + 1,
                "loss_pi": 0.1, "loss_v": 0.2, "loss_win": 0.3,
                "entropy": 1.2, "entropy_norm": 0.6, "approx_kl": 0.004,
                "clipfrac": 0.05, "clipfrac_epoch0": 0.03, "explained_variance": 0.4,
                "staleness_mean": 3.5, "staleness_max": 5, "time_train": 1.2, "wait_s": 0.3,
                "samples_per_s": 4000.0, "lag_s": {"p50": 75.0, "p90": 95.0},
                "nonfinite_skipped": 1 if i == 0 else 0, "illegal_chosen": 0,
                "ring": {"evicted_samples": 10, "stale_dropped_samples": 5},
                "entropy_by_kind": {"COMBAT": {"entropy": 1.1, "entropy_norm": 0.55, "samples": 100}},
                "anchor_kl": 0.35, "anchor_v_mse": 0.08, "anchor_agree": 0.72, "anchor_steps": 1200,
                "loss_fight_win": 0.65, "fight_win_acc": 0.91,
            }
            for i in range(5)
        ],
        {"kind": "gpu", "t": 1035.0, "elapsed": 35.0, "gpus": [{"util": 82, "mem_used_mb": 6400, "temp_c": 88}]},
    ]
    (root / "runs" / "test-run" / "metrics.jsonl").write_text(
        "\n".join(json.dumps(x) for x in metrics_lines) + "\n", encoding="utf-8"
    )
    (root / "runs" / "test-run" / "errors.jsonl").write_text(
        json.dumps({"msg": "sample error"}) + "\n", encoding="utf-8"
    )

    # Checkpoint + eval
    (root / "checkpoints" / "coop" / "demo.pt").write_bytes(b"pt-bytes")
    (root / "checkpoints" / "coop" / "eval_demo.json").write_text(
        json.dumps({
            "mode": "unified",
            "model": "checkpoints/coop/demo.pt",
            "ascension": 10,
            "results": [{"party": "IRONCLAD", "games": 10, "wins": 6, "win_rate": 0.6, "avg_floor": 35.2, "dec_per_s": 100.0}],
        }),
        encoding="utf-8",
    )
    return root


class WebDashboardDataTests(unittest.TestCase):
    def test_distill_parser_and_progress(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            log_path = root / "runs" / "distill_test_20261225.log"
            parsed = D.parse_distill_log(log_path)
            s = parsed["summary"]
            self.assertEqual(s["status"], "active")
            self.assertEqual(s["iter"], 560)
            self.assertEqual(s["total_iters"], 800)
            self.assertAlmostEqual(s["progress_pct"], 70.0, places=1)
            self.assertEqual(s["ep_done"], 9)
            self.assertEqual(s["ep_wins"], 1)
            self.assertAlmostEqual(s["ep_floor"], 24.9, places=1)
            self.assertEqual(s["rb"], 15000)
            self.assertAlmostEqual(s["sps"], 81.0, places=1)
            self.assertEqual(len(s["teachers"]), 5)
            self.assertEqual(parsed["char_keys"], ["DE", "IR", "NE", "RE", "SI"])
            self.assertAlmostEqual(s["per_char_agree"]["IR"], 0.85, places=2)
            self.assertIsNotNone(s["eta_s"])

    def test_ppo_parser_and_alarms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            d = D.load_ppo_run(root, "test-run")
            self.assertEqual(d["summary"]["decisions"], 5000)
            self.assertEqual(d["summary"]["error_count"], 1)
            self.assertEqual(d["summary"]["expected_hosts"], 8)
            titles = {a["title"] for a in d["alarms"]}
            self.assertIn("Learner bottleneck (backpressure)", titles)
            self.assertIn("Samples dropped", titles)
            self.assertIn("Policy lag high", titles)
            self.assertIn("Epoch-0 clip fraction > 2%", titles)
            self.assertIn("Numerical / legality issue", titles)
            self.assertIn("Protocol / ERROR frames recorded", titles)
            self.assertIn("High GPU temperature", titles)
            for k in ("anchor_kl", "anchor_v_mse", "anchor_agree", "anchor_steps", "loss_fight_win", "fight_win_acc"):
                self.assertIn(k, d["series"]["learner"])
                self.assertEqual(len(d["series"]["learner"][k]), 5)
            self.assertAlmostEqual(d["summary"]["last_learner"]["anchor_agree"], 0.72, places=2)
            self.assertAlmostEqual(d["summary"]["last_learner"]["fight_win_acc"], 0.91, places=2)

    def test_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            with self.assertRaises(ValueError):
                D.resolve_under(root / "runs", "../secret.txt")
            with self.assertRaises(ValueError):
                D.save_run_config(root, "../bad.json", {"run_name": "x", "model": {}, "ppo": {}, "actor": {}, "hosts": {}, "learner": {}})

    def test_config_and_sampling_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            cfg = D.read_run_config(root, "test_run.json")["data"]
            cfg["ppo"]["lr"] = 2e-5
            D.save_run_config(root, "test_run_copy.json", cfg)
            reloaded = D.read_run_config(root, "test_run_copy.json")["data"]
            self.assertAlmostEqual(reloaded["ppo"]["lr"], 2e-5)

            D.save_sampling(root, "test-run", {"lineups": [["DEFECT", 1.0]], "ascensions": [[5, 0.5], [10, 0.5]]})
            samp = D.read_sampling(root, "test-run")["data"]
            self.assertEqual(samp["lineups"], [["DEFECT", 1.0]])
            with self.assertRaises(ValueError):
                D.save_sampling(root, "test-run", {"lineups": [["DEFECT", -1]], "ascensions": [[10, 1.0]]})

    def test_crlf_log_filename_supported(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            # WSL/drvfs maps trailing CR in filenames to U+F00D on Windows
            crlf_name = "distill_crlf_20261225.log\uf00d"
            crlf_path = root / "runs" / crlf_name
            crlf_path.write_text(SAMPLE_DISTILL_LOG, encoding="utf-8")
            logs = D.list_distill_logs(root)
            self.assertTrue(any(item["file"] == crlf_name for item in logs))
            self.assertTrue(any(item["display_name"] == "distill_crlf_20261225.log" for item in logs))
            tail = D.tail_log(root, crlf_name, lines=5)
            self.assertTrue(tail["lines"])


class WebDashboardHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = _make_fake_repo(Path(self._td.name))
        self.server = create_server(self.root, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._td.cleanup()

    def _get(self, path: str) -> tuple[int, str]:
        with urllib.request.urlopen(self.base + path, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_end_to_end_endpoints(self) -> None:
        code, html = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn("SpireNet Training Dashboard", html)

        code, body = self._get("/api/overview")
        self.assertEqual(code, 200)
        ov = json.loads(body)
        self.assertIn("system", ov)
        self.assertEqual(ov["active_distill"]["summary"]["iter"], 560)

        code, body = self._get("/api/runs")
        self.assertEqual(code, 200)
        runs = json.loads(body)
        self.assertEqual(runs["ppo_runs"][0]["name"], "test-run")

        code, body = self._get("/api/ppo/test-run")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["summary"]["decisions"], 5000)

        code, body = self._get("/api/distill?file=distill_test_20261225.log")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["summary"]["iter"], 560)

        code, body = self._get("/api/configs")
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)["run_configs"])

        code, body = self._get("/api/logs/tail?file=distill_test_20261225.log&lines=5")
        self.assertEqual(code, 200)
        self.assertLessEqual(len(json.loads(body)["lines"]), 5)

        code, body = self._get("/api/checkpoints")
        self.assertEqual(code, 200)
        ck = json.loads(body)
        self.assertEqual(len(ck["checkpoints"]), 1)
        self.assertEqual(len(ck["evaluations"]), 1)

    def test_v3_eval_discovery_and_seat_group_series(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_fake_repo(Path(td))
            (root / "checkpoints" / "coop" / "v3_moe8_v1074_baseline.json").write_text(
                json.dumps({
                    "mode": "unified-suite",
                    "model": "runs/coop-multichar-v3-moe8/ckpt/latest.pt",
                    "version": 1074,
                    "ascension": 10,
                    "results": [
                        {
                            "party": "IRONCLAD",
                            "games": 2,
                            "wins": 1,
                            "win_rate": 0.5,
                            "avg_floor": 42.0,
                            "per_seed": [
                                {"win": True, "floor": 51, "fight_win_last": 0.8},
                                {"win": False, "floor": 45, "fight_win_last": 0.4},
                            ],
                        },
                        {
                            "party": "IRONCLAD+SILENT",
                            "games": 2,
                            "wins": 0,
                            "win_rate": 0.0,
                            "avg_floor": 45.5,
                            "per_seed": [
                                {"win": False, "floor": 45, "fight_win_last": 0.3},
                                {"win": False, "floor": 46, "fight_win_last": 0.2},
                            ],
                        },
                    ],
                }),
                encoding="utf-8",
            )
            evals = D.list_evaluations(root)
            v3 = next(e for e in evals if e["label"] == "v3_moe8_v1074_baseline")
            self.assertEqual(v3["version"], 1074)
            self.assertEqual(v3["groups"], {"1p": 0.5, "2p": 0.0})
            self.assertEqual(v3["act3_double_boss_losses"], 3)
            self.assertIsNotNone(v3["fight_win_calibration"])
            self.assertGreater(v3["fight_win_calibration"]["delta"], 0.4)

            ppo = D.load_ppo_run(root, "test-run")
            sg = ppo["series"]["seat_group_win_rate"]
            self.assertTrue(any(s["name"] == "1p" for s in sg))

        code, body = self._get("/api/sampling?run=test-run")
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)["exists"])

        # Control file toggle
        code, res = self._post("/api/control/stop-file", {"run": "test-run", "present": True})
        self.assertEqual(code, 200)
        self.assertTrue(res["present"])
        self.assertTrue((self.root / "runs" / "test-run" / "STOP").exists())
        code, res = self._post("/api/control/stop-file", {"run": "test-run", "present": False})
        self.assertEqual(code, 200)
        self.assertFalse(res["present"])

        # Settings roundtrip
        code, res = self._post("/api/settings", {"poll_interval_ms": 5000})
        self.assertEqual(code, 200)
        self.assertEqual(res["poll_interval_ms"], 5000)

        # Traversal returns 400
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/logs/tail?file=" + urllib.parse.quote("../config.json"))
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
