"""Record each worker in its own memory scope."""
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parent.parent / "k1-prefill-20261219-r7/main"
sys.path.insert(0, str(base))
from worker import CAP

attempt = Path(sys.argv[sys.argv.index("--attempt-dir") + 1])
trace = attempt.with_suffix(".data")
cmd = ["sudo", "-n", "systemd-run", "--scope", "--quiet", "-p", f"MemoryMax={CAP}",
       "-p", "MemorySwapMax=0", "perf", "record", "-N", "--clockid", "mono", "-T",
       "--sample-cpu", "-F", "199", "-e", "cpu-clock:u", "-o", str(trace), "--",
       sys.executable, "-B", str(base / "worker.py"), *sys.argv[1:]]
subprocess.run(cmd, check=True)
with attempt.with_suffix(".txt").open("xb") as out:
    subprocess.run(["sudo", "-n", "perf", "script", "-i", str(trace), "--show-lost-events",
                    "-F", "comm,pid,cpu,time,sym,symoff,dso"], stdout=out, check=True)
subprocess.run(["grep", "-qm1", "^[[:space:]]*llama-server ", str(attempt.with_suffix(".txt"))], check=True)

