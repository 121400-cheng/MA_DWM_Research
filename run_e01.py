"""Execute the predeclared E01 gates in order."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from adapters.supermimic_adapter import load_original
from evaluation.io import write_csv, write_json
from evaluation.single_agent_equivalence import evaluate
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import SingleAgentWorldModel
from run_e00 import sha256


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    exp = ROOT / "experiments/E01"
    exp.mkdir(parents=True, exist_ok=True)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    status = {"status": "running", "stage": "provenance",
              "utc_start": datetime.now(timezone.utc).isoformat()}
    try:
        e00 = ROOT / "experiments/E00"
        summary = json.loads((e00 / "summary.json").read_text(encoding="utf-8"))
        if summary["status"] != "passed" or sha256(e00 / "fixture.pt") != summary["fixture_sha256"]:
            raise RuntimeError("E00 did not pass or the frozen fixture changed")
        for name, digest in summary["checkpoint_hashes"].items():
            if sha256(ROOT / "checkpoints" / name) != digest:
                raise RuntimeError(f"Frozen checkpoint hash mismatch: {name}")
        provenance = json.loads((ROOT / "source_audit/provenance.json").read_text())
        e00_cfg = json.loads((ROOT / "configs/e00.json").read_text())
        runtime = Path(e00_cfg["source"])
        simulator = Path(e00_cfg["sim_source"])
        for entry in provenance["mapping"]:
            path = Path(entry["source"])
            if ((path.suffix == ".py" and (path.is_relative_to(runtime) or path.is_relative_to(simulator)))
                    or path == (runtime / e00_cfg["motion"]).resolve()):
                if sha256(path) != entry["sha256"]:
                    raise RuntimeError(f"Original runtime source or reference changed: {path}")

        protocol = ROOT / "configs/e01.json"
        cfg = json.loads(protocol.read_text())
        protocol_hash = sha256(protocol)
        frozen_protocol = exp / "protocol_sha256.txt"
        if frozen_protocol.exists():
            if frozen_protocol.read_text().strip() != protocol_hash:
                raise RuntimeError("The original E01 protocol changed after the first gate run")
        else:
            frozen_protocol.write_text(protocol_hash + "\n", encoding="ascii")
        status["protocol_sha256"] = protocol_hash
        e00_cfg["checkpoint"] = str(ROOT / "checkpoints")
        torch.set_num_threads(cfg["cpu_threads"])
        env, runner, wm, actor, critic, learner = load_original(e00_cfg)
        try:
            fixture = torch.load(e00 / "fixture.pt", map_location=e00_cfg["device"], weights_only=True)
            single = SingleAgentWorldModel(wm.dynamics, wm.sim_context.output_dim)
            model = MultiAgentWorldModel(single)
            status["stage"] = "N=1 strict equivalence"
            rows, ns = evaluate(env, runner, wm, actor, critic, learner, model, fixture,
                                cfg["precision"], e00_cfg["actor_seed"])
            write_csv(reports / "E01_single_agent_equivalence.csv", rows)
            for row in rows:
                print(row, flush=True)
            if not all(row["passed"] for row in rows):
                raise RuntimeError("N=1 gate failed; later modules must not be evaluated")
            status["n1_checks"] = len(rows)
            if args.gate_only:
                status["status"] = "n1_passed"
            else:
                from evaluation.full_validation import evaluate_remaining
                evaluate_remaining(ROOT, cfg, wm, model, fixture, ns, status)
                status["status"] = "passed"
        finally:
            env.close()
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        status["utc_end"] = datetime.now(timezone.utc).isoformat()
        write_json(exp / "status.json", status)


if __name__ == "__main__":
    main()
