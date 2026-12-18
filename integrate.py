"""Install this extension in a fresh, pinned tau2 checkout. No model calls."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

BASE = "d92229001ad574251e4696545abcae1e74c3edaf"
ROOT = Path(__file__).resolve().parent
CHECKS = {
    "src/tau2/registry.py": "808a23490b25e32dd2589b09be33c493c9a4a7322cf0fd8ac31c2b96cde319bf",
    "src/tau2/orchestrator/orchestrator.py": "f85cc90d188418c74f1d782e5d25cc1a96cd2a5ad40c3d5d0382febe2addee89",
}
FILES = [
    "src/tau2/agent/policy_guardrail.py", "src/tau2/agent/deterministic_repair.py",
    "tests/test_policy_guardrail.py", "tests/test_deterministic_repair.py",
    "scripts/retail_guardrail_metrics.py", "scripts/retail_protocol_stats.py",
]


def install(target):
    if (target / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=target, text=True)
        if head.strip() != BASE:
            raise SystemExit(f"Use a fresh checkout of {BASE}")
    for name, digest in CHECKS.items():
        if hashlib.sha256((target / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Unexpected file or line endings: {name}. Use a clean LF checkout.")
    for name in FILES:
        if (target / name).exists():
            raise SystemExit(f"Refusing to overwrite {name}")
        if not (ROOT / name).is_file():
            raise SystemExit(f"Missing {name}")
    patch = str(ROOT / "integration.patch")
    subprocess.run(["git", "apply", "--check", patch], cwd=target, check=True)
    subprocess.run(["git", "apply", patch], cwd=target, check=True)
    for name in FILES:
        (target / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, target / name)
    print("Installed E1, E2 and E3 in", target)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python integrate.py PATH_TO_CLEAN_TAU2")
    install(Path(sys.argv[1]).resolve())
