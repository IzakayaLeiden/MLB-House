from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
from datetime import UTC, date, datetime, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import parse_qs, urlparse

GAME_TYPES = ("R", "F", "D", "L", "W")
SELECTED_DATE = date(2099, 7, 24)
START = datetime.combine(SELECTED_DATE, time(20), tzinfo=UTC)
DIGEST = "a" * 64
TEAM_FEATURES = (
    "home_team_win_pct_30",
    "home_team_win_pct_30_missing",
    "home_team_run_diff_pg_30",
    "home_team_run_diff_pg_30_missing",
    "home_team_win_pct_season",
    "home_team_win_pct_season_missing",
    "away_team_win_pct_30",
    "away_team_win_pct_30_missing",
    "away_team_run_diff_pg_30",
    "away_team_run_diff_pg_30_missing",
    "away_team_win_pct_season",
    "away_team_win_pct_season_missing",
)


class FixtureHandler(BaseHTTPRequestHandler):
    requests: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        type(self).requests.append(self.path)
        if parsed.path == "/api/v1/no-go/schedule":
            payload = {"dates": []}
        elif parsed.path == "/api/v1/schedule":
            query = parse_qs(parsed.query)
            start_date = query.get("startDate", [""])[0]
            if "hydrate" not in query:
                payload = _population()
            elif start_date == "2098-01-01":
                payload = {"dates": []}
            else:
                payload = _historical_population(int(start_date[:4]))
        elif parsed.path.startswith("/api/v1/game/") and parsed.path.endswith("/feed/live"):
            payload = _feed(int(parsed.path.split("/")[4]))
        else:
            self.send_error(404)
            return
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        return


def _population() -> dict[str, object]:
    games = []
    for index, game_type in enumerate(GAME_TYPES, start=1):
        game_pk = 9000 + index
        games.append(
            {
                "gamePk": game_pk,
                "gameDate": START.isoformat(),
                "gameType": game_type,
                "officialDate": SELECTED_DATE.isoformat(),
                "status": {
                    "abstractGameState": "Preview",
                    "detailedState": "Scheduled",
                    "startTimeTBD": False,
                },
                "teams": {
                    "away": {"team": {"name": f"Away {game_pk}"}},
                    "home": {"team": {"name": f"Home {game_pk}"}},
                },
            }
        )
    return {"dates": [{"games": games}]}


def _historical_population(season: int) -> dict[str, object]:
    games = []
    for index in range(20):
        pair = ((1, 2), (2, 1), (3, 4), (4, 3))[index % 4]
        home_id, away_id = pair
        home_won = home_id in {1, 3}
        start = datetime(season, 4, 1 + index, 20, tzinfo=UTC)
        games.append(
            {
                "gamePk": season * 1000 + index,
                "gameDate": start.isoformat(),
                "gameType": "R",
                "season": str(season),
                "status": {
                    "abstractGameState": "Final",
                    "detailedState": "Final",
                    "codedGameState": "F",
                    "completedAt": (start.replace(hour=23)).isoformat(),
                },
                "teams": {
                    "away": {"team": {"id": away_id, "name": f"Away {away_id}"}},
                    "home": {"team": {"id": home_id, "name": f"Home {home_id}"}},
                },
                "linescore": {
                    "teams": {
                        "away": {"runs": 2 if home_won else 5},
                        "home": {"runs": 5 if home_won else 2},
                    }
                },
            }
        )
    return {"dates": [{"games": games}]}


def _feed(game_pk: int) -> dict[str, object]:
    return {
        "gameData": {
            "game": {
                "pk": game_pk,
                "type": GAME_TYPES[game_pk - 9001],
                "season": str(SELECTED_DATE.year),
            },
            "teams": {"away": {"id": game_pk * 2}, "home": {"id": game_pk * 2 + 1}},
            "status": {"abstractGameState": "Preview"},
            "datetime": {"dateTime": START.isoformat()},
        }
    }


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _bundle(root: Path) -> str:
    """Write literal ABI documents without importing product artifact helpers."""
    model = {
        "schema_version": "mlb-predictor.logistic-model/v1",
        "model_type": "sklearn.linear_model.LogisticRegression",
        "feature_names": list(TEAM_FEATURES),
        "imputation_values": [0.0] * len(TEAM_FEATURES),
        "scaler_mean": [0.0] * len(TEAM_FEATURES),
        "scaler_scale": [1.0] * len(TEAM_FEATURES),
        "coefficients": [0.0] * len(TEAM_FEATURES),
        "intercept": 0.0,
        "probability_epsilon": 1e-6,
        "game_types": list(GAME_TYPES),
        "feature_bundle": "T",
        "training_contract_sha256": DIGEST,
    }
    model_canonical = _canonical(model)
    model_stored = model_canonical + b"\n"
    semantic = _sha256(
        _canonical(
            {
                name: model[name]
                for name in (
                    "model_type",
                    "feature_names",
                    "imputation_values",
                    "scaler_mean",
                    "scaler_scale",
                    "coefficients",
                    "intercept",
                    "probability_epsilon",
                )
            }
        )
    )
    model_version = f"sha256:{semantic}"
    manifest = {
        "schema_version": "mlb-predictor.promoted-bundle/v1",
        "model_filename": "model.json",
        "model_version": model_version,
        "model_semantic_sha256": semantic,
        "model_canonical_sha256": _sha256(model_canonical),
        "model_stored_sha256": _sha256(model_stored),
        "model_stored_size": len(model_stored),
        "source_commit": "b" * 40,
        "package_version": "0.1.0",
        "config_sha256": DIGEST,
        "feature_schema_sha256": DIGEST,
        "training_contract_sha256": DIGEST,
        "candidate_policy_sha256": DIGEST,
        "dataset_receipt_sha256": DIGEST,
        "candidate_lock_receipt_sha256": DIGEST,
        "selection_receipt_sha256": DIGEST,
        "holdout_open_receipt_sha256": DIGEST,
        "evaluation_receipt_sha256": DIGEST,
        "parity_receipt_sha256": DIGEST,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.json").write_bytes(model_stored)
    (root / "manifest.json").write_bytes(_canonical(manifest) + b"\n")
    return model_version


def _network_guard(root: Path, port: int) -> Path:
    guard = root / "socket_guard"
    guard.mkdir()
    destinations = root / "socket_destinations.jsonl"
    destinations.write_text("", encoding="utf-8")
    (guard / "sitecustomize.py").write_text(
        "import json\n"
        "import socket\n"
        "\n"
        f"_ALLOWED_ADDRESS = ('127.0.0.1', {port})\n"
        f"_DESTINATIONS_PATH = {str(destinations)!r}\n"
        "_socket_type = socket.socket\n"
        "_create_connection = socket.create_connection\n"
        "def _check_address(address):\n"
        "    with open(_DESTINATIONS_PATH, 'a', encoding='utf-8') as destination_log:\n"
        "        destination_log.write(json.dumps(address) + '\\n')\n"
        "    if address != _ALLOWED_ADDRESS:\n"
        "        raise OSError('network access denied by wheel smoke')\n"
        "class GuardedSocket(_socket_type):\n"
        "    def connect(self, address):\n"
        "        _check_address(address)\n"
        "        return super().connect(address)\n"
        "    def connect_ex(self, address):\n"
        "        _check_address(address)\n"
        "        return super().connect_ex(address)\n"
        "def create_connection(address, *args, **kwargs):\n"
        "    _check_address(address)\n"
        "    return _create_connection(address, *args, **kwargs)\n"
        "socket.socket = GuardedSocket\n"
        "socket.create_connection = create_connection\n"
        "from mlb_predictor.config import ApiConfig, PredictorConfig, RetryConfig\n"
        "import mlb_predictor.cli\n"
        "\n"
        f"mlb_predictor.cli.PredictorConfig = lambda: PredictorConfig(api=ApiConfig(base_url='http://127.0.0.1:{port}/api/v1', retry=RetryConfig(max_retries=7, timeout_seconds=1.25)))\n"
        "import os\n"
        "from pathlib import Path\n"
        "from urllib.parse import urlparse\n"
        "from mlb_predictor.errors import ArtifactError\n"
        "from mlb_predictor.modeling import lifecycle, offline\n"
        "from mlb_predictor.modeling.authority import LocalMhalFake\n"
        "_production_context = lifecycle._context\n"
        "def _wheel_smoke_context(arguments, config):\n"
        "    if arguments.authority != 'synthetic://local-pr1':\n"
        "        return _production_context(arguments, config)\n"
        "    state = os.environ.get('MLB_PREDICTOR_WHEEL_SMOKE_MHAL_STATE')\n"
        "    parsed = urlparse(config.api.base_url)\n"
        "    if (not state or parsed.scheme != 'http' or parsed.hostname != '127.0.0.1'\n"
        "            or parsed.port != _ALLOWED_ADDRESS[1]):\n"
        "        raise ArtifactError('synthetic wheel smoke context is invalid')\n"
        "    return offline.LifecycleContext(\n"
        "        run_id=str(arguments.run_id), source_commit=arguments.source_commit,\n"
        "        config_sha256=config.sha256, contract_id='synthetic-wheel-smoke-v1',\n"
        "        authority_uri='synthetic://local-pr1', authority=LocalMhalFake(Path(state)),\n"
        "        candidate_policy_approver_ids=('synthetic-model-governance',),\n"
        "        holdout_base_url=config.api.base_url,\n"
        "        holdout_timeout_seconds=config.api.retry.timeout_seconds,\n"
        "        historical_max_retries=config.api.retry.max_retries,\n"
        "    )\n"
        "lifecycle._context = _wheel_smoke_context\n",
        encoding="utf-8",
    )
    return guard


def _expected_requests() -> list[str]:
    population = "/api/v1/schedule?endDate=2099-07-26&gameType=D%2CF%2CL%2CR%2CW&sportId=1&startDate=2099-07-23"
    history = "/api/v1/schedule?endDate=2099-07-23&gameType=D%2CF%2CL%2CR%2CW&hydrate=linescore&sportId=1&startDate=2098-01-01"
    requests = [population]
    for game_pk in range(9001, 9006):
        requests.extend((f"/api/v1/game/{game_pk}/feed/live", history))
    return requests


def _run_lifecycle_no_go(
    cli: str, root: Path, environment: dict[str, str], port: int
) -> dict[str, str]:
    config = root / "synthetic-lifecycle.toml"
    config.write_text(
        "\n".join(
            (
                "holdout_season = 2025",
                "[api]",
                f'base_url = "http://127.0.0.1:{port}/api/v1/no-go"',
                "sport_id = 1",
                "[api.retry]",
                "max_retries = 0",
                "timeout_seconds = 1.25",
                "[features]",
                'canonical_timezone = "America/New_York"',
                "schema_version = 1",
                "[model]",
                "random_state = 20260724",
                "epsilon = 1e-15",
                "",
            )
        ),
        encoding="utf-8",
    )
    lifecycle_root = root / "synthetic-lifecycle"
    lifecycle_environment = {
        **environment,
        "MLB_PREDICTOR_WHEEL_SMOKE_MHAL_STATE": str(root / "synthetic-mhal.json"),
    }
    common = (
        "--root",
        str(lifecycle_root),
        "--config",
        str(config),
        "--run-id",
        "00000000-0000-0000-0000-000000000001",
        "--source-commit",
        "a" * 40,
        "--authority",
        "synthetic://local-pr1",
    )
    expected = {
        "audit-availability": (
            1,
            b"mlb-predict: HISTORICAL_COVERAGE_FAILED: HISTORICAL_COVERAGE_FAILED\n",
        ),
        "build-dataset": (1, b"mlb-predict: PREDECESSOR_MISSING: PREDECESSOR_MISSING\n"),
        **{
            stage: (
                1,
                b"mlb-predict: PREDECESSOR_MISSING: PREDECESSOR_MISSING\n",
            )
            for stage in (
                "seal-candidates",
                "select",
                "open-holdout",
                "evaluate",
                "verify-parity",
                "promote",
            )
        },
    }
    for stage, (exit_code, stderr) in expected.items():
        completed = subprocess.run(
            [cli, stage, *common],
            check=False,
            capture_output=True,
            env=lifecycle_environment,
            timeout=30,
        )
        if (completed.returncode, completed.stdout, completed.stderr) != (exit_code, b"", stderr):
            raise SystemExit(
                f"installed lifecycle {stage} mismatch: exit={completed.returncode} "
                f"stdout={completed.stdout!r} stderr={completed.stderr!r}"
            )
    receipts = lifecycle_root / "receipts"
    if {path.name for path in receipts.iterdir()} != {"availability-audit.json"}:
        raise SystemExit(f"installed lifecycle receipt set mismatch: {tuple(receipts.iterdir())!r}")
    audit = json.loads((receipts / "availability-audit.json").read_text(encoding="utf-8"))
    payload = audit["document"]["payload"]
    if (
        audit["document"]["state"] != "NO_GO"
        or payload.get("decision") != "NO_GO"
        or payload.get("reason") != "HISTORICAL_COVERAGE_FAILED"
        or payload.get("contract_id") != "synthetic-wheel-smoke-v1"
    ):
        raise SystemExit(f"installed lifecycle audit receipt mismatch: {audit!r}")
    if (lifecycle_root / "model").exists() or (lifecycle_root / "promoted.json").exists():
        raise SystemExit("installed lifecycle published a model after permanent NO_GO")
    audit_requests = FixtureHandler.requests[-11:]
    if len(audit_requests) != 11 or any("2025" in request for request in audit_requests):
        raise SystemExit(f"installed lifecycle audit transport mismatch: {audit_requests!r}")
    for season, request in zip(range(2014, 2025), audit_requests, strict=True):
        query = parse_qs(urlparse(request).query)
        if (
            urlparse(request).path != "/api/v1/no-go/schedule"
            or query.get("startDate") != [f"{season}-01-01"]
            or query.get("endDate") != [f"{season}-12-31"]
            or query.get("hydrate") != ["linescore"]
        ):
            raise SystemExit(f"installed lifecycle audit request mismatch: {request!r}")
    return {
        "receipt": "availability-audit.json",
        "receipt_sha256": audit["document"]["sha256"],
        "root": str(lifecycle_root),
    }


def _run_lifecycle_success(
    cli: str, root: Path, environment: dict[str, str], port: int
) -> dict[str, object]:
    config = root / "synthetic-success.toml"
    config.write_text(
        "\n".join(
            (
                "holdout_season = 2025",
                "[api]",
                f'base_url = "http://127.0.0.1:{port}/api/v1"',
                "sport_id = 1",
                "[api.retry]",
                "max_retries = 0",
                "timeout_seconds = 1.25",
                "[features]",
                'canonical_timezone = "America/New_York"',
                "schema_version = 1",
                "[model]",
                "random_state = 20260724",
                "epsilon = 1e-15",
                "",
            )
        ),
        encoding="utf-8",
    )
    lifecycle_root = root / "synthetic-success-lifecycle"
    lifecycle_environment = {
        **environment,
        "MLB_PREDICTOR_WHEEL_SMOKE_MHAL_STATE": str(root / "synthetic-success-mhal.json"),
    }
    common = (
        "--root",
        str(lifecycle_root),
        "--config",
        str(config),
        "--run-id",
        "00000000-0000-0000-0000-000000000002",
        "--source-commit",
        "c" * 40,
        "--authority",
        "synthetic://local-pr1",
    )
    expected_states = (
        ("audit-availability", "AVAILABILITY_AUDITED"),
        ("build-dataset", "DATASET_BUILT"),
        ("seal-candidates", "CANDIDATES_SEALED"),
        ("select", "SELECTED"),
        ("open-holdout", "HOLDOUT_OPENED"),
        ("evaluate", "EVALUATED"),
        ("verify-parity", "PARITY_VERIFIED"),
        ("promote", "PROMOTED"),
    )
    receipts: dict[str, str] = {}
    receipt_names = {
        "audit-availability": "availability-audit.json",
        "build-dataset": "dataset.json",
        "seal-candidates": "candidate-lock.json",
        "select": "selection.json",
        "open-holdout": "holdout-open.json",
        "evaluate": "evaluation.json",
        "verify-parity": "parity.json",
        "promote": "promoted.json",
    }
    for stage, state in expected_states:
        completed = subprocess.run(
            [cli, stage, *common],
            check=False,
            capture_output=True,
            env=lifecycle_environment,
            timeout=90,
        )
        if (completed.returncode, completed.stdout, completed.stderr) != (0, b"", b""):
            raise SystemExit(
                f"installed synthetic lifecycle {stage} failed: exit={completed.returncode} "
                f"stdout={completed.stdout!r} stderr={completed.stderr!r}"
            )
        receipt_path = lifecycle_root / "receipts" / receipt_names[stage]
        document = json.loads(receipt_path.read_text(encoding="utf-8"))["document"]
        if (
            document.get("state") != state
            or document["payload"].get("contract_id") != "synthetic-wheel-smoke-v1"
            or document["payload"].get("root_identity") != str(lifecycle_root.resolve())
        ):
            raise SystemExit(
                f"installed synthetic lifecycle receipt mismatch: {stage} {document!r}"
            )
        receipts[stage] = document["sha256"]
    promoted_wrapper = json.loads(
        (lifecycle_root / "receipts" / "promoted.json").read_text(encoding="utf-8")
    )
    promoted = promoted_wrapper["document"]
    if promoted["payload"].get("artifact_root") != str(lifecycle_root.resolve()):
        raise SystemExit("synthetic promotion escaped its temporary lifecycle root")
    promoted_blobs = promoted_wrapper.get("blobs")
    if not isinstance(promoted_blobs, dict) or set(promoted_blobs) != {
        "receipt",
        "model",
        "manifest",
    }:
        raise SystemExit("synthetic promotion did not publish the exact promoted artifacts")
    for name in ("model", "manifest"):
        descriptor = promoted_blobs[name]
        path_text = descriptor.get("path") if isinstance(descriptor, dict) else None
        stored_sha256 = descriptor.get("stored_sha256") if isinstance(descriptor, dict) else None
        if not isinstance(path_text, str) or not isinstance(stored_sha256, str):
            raise SystemExit(f"synthetic promoted {name} descriptor is invalid")
        artifact_path = (lifecycle_root / path_text).resolve()
        if (
            lifecycle_root.resolve() not in artifact_path.parents
            or not artifact_path.is_file()
            or _sha256(artifact_path.read_bytes()) != stored_sha256
        ):
            raise SystemExit(f"synthetic promoted {name} artifact does not resolve under its root")
    holdout_requests = [
        request
        for request in FixtureHandler.requests
        if parse_qs(urlparse(request).query).get("startDate") == ["2025-01-01"]
    ]
    if len(holdout_requests) != 1:
        raise SystemExit(f"synthetic lifecycle acquired holdout {len(holdout_requests)} times")
    return {
        "authority": "synthetic://local-pr1",
        "receipt_sha256": receipts,
        "root": str(lifecycle_root),
        "stages": [stage for stage, _ in expected_states],
    }


def _assert_packaged_resources_are_model_free(cli: str, environment: dict[str, str]) -> None:
    python = Path(cli).with_name("python")
    completed = subprocess.run(
        [
            str(python),
            "-c",
            (
                "from importlib import resources; "
                "path = resources.files('mlb_predictor').joinpath('resources', 'model'); "
                "raise SystemExit(path.is_dir() or path.is_file())"
            ),
        ],
        check=False,
        capture_output=True,
        env=environment,
        timeout=30,
    )
    if completed.returncode != 0:
        raise SystemExit(
            f"installed wheel contains a packaged model resource: {completed.stderr!r}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli")
    parser.add_argument("--work-root", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.work_root.mkdir(parents=True, exist_ok=True)
    bundle_root = arguments.work_root / "bundle"
    state_root = arguments.work_root / "state"
    cli = arguments.cli or str(
        Path(sys.executable).parent / ("mlb-predict.exe" if os.name == "nt" else "mlb-predict")
    )
    model_version = _bundle(bundle_root)
    FixtureHandler.requests.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        guard = _network_guard(arguments.work_root, port)
        environment = {
            **os.environ,
            "PYTHONPATH": str(guard),
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "ALL_PROXY": "",
            "NO_PROXY": "*",
        }
        completed = subprocess.run(
            [
                cli,
                "predict",
                SELECTED_DATE.isoformat(),
                "--bundle-root",
                str(bundle_root),
                "--state-root",
                str(state_root),
            ],
            check=False,
            capture_output=True,
            env=environment,
            timeout=30,
        )
        negative = _run_lifecycle_no_go(cli, arguments.work_root, environment, port)
        _assert_packaged_resources_are_model_free(cli, environment)
        positive = _run_lifecycle_success(cli, arguments.work_root, environment, port)
        _assert_packaged_resources_are_model_free(cli, environment)
        no_go_root = arguments.work_root / "synthetic-lifecycle"
        if (
            (no_go_root / "model").exists()
            or (no_go_root / "promoted.json").exists()
            or (no_go_root / "receipts" / "promoted.json").exists()
        ):
            raise SystemExit("synthetic success contaminated the permanent NO_GO lifecycle root")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    if completed.returncode != 0 or completed.stderr != b"":
        raise SystemExit(
            f"installed prediction failed: exit={completed.returncode} stderr={completed.stderr!r}"
        )
    expected_rows = [
        "\t".join(
            (
                str(game_pk),
                START.isoformat(timespec="seconds"),
                f"Away {game_pk}",
                f"Home {game_pk}",
                "0.5",
                "0.5",
                f"Home {game_pk}",
                "none",
                model_version,
                "PREVIEW",
            )
        )
        for game_pk in range(9001, 9006)
    ]
    expected_tsv = (
        "\n".join(
            (
                "game_pk\tstart_time\taway_team\thome_team\taway_win_probability\thome_win_probability\tpredicted_winner\twarnings\tmodel_version\tstatus",
                *expected_rows,
            )
        )
        + "\n"
    ).encode("utf-8")
    if completed.stdout != expected_tsv:
        raise SystemExit(f"installed prediction TSV mismatch: stdout={completed.stdout!r}")
    if FixtureHandler.requests[: len(_expected_requests())] != _expected_requests():
        raise SystemExit(
            f"installed prediction request sequence mismatch: {FixtureHandler.requests!r}"
        )
    destinations = [
        json.loads(line)
        for line in (arguments.work_root / "socket_destinations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    if not destinations or any(destination != ["127.0.0.1", port] for destination in destinations):
        raise SystemExit(f"installed prediction network destination mismatch: {destinations!r}")
    print(
        json.dumps(
            {
                "chains": {
                    "negative_permanent_2025_no_go": negative,
                    "positive_synthetic_temporary": positive,
                },
                "game_types": list(GAME_TYPES),
                "harness": "sitecustomize-loopback-config-and-socket-guard",
                "kind": "installed-wheel-cli-e2e",
                "model_version": model_version,
                "network": {
                    "holdout_2025_acquisitions": 1,
                    "loopback_only": True,
                },
                "request_count": len(FixtureHandler.requests),
                "status": "passed",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
