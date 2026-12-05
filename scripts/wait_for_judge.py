"""Block until the judge server answers /v1/models, the server process exits, or time runs out.

    python scripts/wait_for_judge.py [URL] [SECONDS]

Reads the server's pid from judge_server.pid (written by start_judge.sh) so a crash is reported at once, with the
end of judge_server.log, instead of after the full timeout.
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1/models"
deadline = time.time() + float(sys.argv[2] if len(sys.argv) > 2 else 900)
pid_file, log_file = Path("judge_server.pid"), Path(os.environ.get("JUDGE_LOG", "judge_server.log"))


def server_exited() -> bool:
    try:
        os.kill(int(pid_file.read_text().strip()), 0)
        return False
    except (FileNotFoundError, ValueError):
        return False  # no pid file: cannot tell, keep waiting
    except ProcessLookupError:
        return True


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    if log_file.exists():
        print("".join(log_file.read_text(errors="replace").splitlines(keepends=True)[-40:]), file=sys.stderr)
    sys.exit(1)


while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            models = [m["id"] for m in json.load(resp)["data"]]
            print(f"Judge server ready: {models}")
            sys.exit(0)
    except Exception:
        if server_exited():
            fail(f"Judge server exited before it was ready. Last lines of {log_file}:")
        time.sleep(5)
fail(f"Judge server did not come up in time. Last lines of {log_file}:")
