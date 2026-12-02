"""Memory guard for one model process on macOS (no dependencies).

    python3 memguard.py --pid PID [--min-gb 45] [--poll 1]
    python3 memguard.py --show

Sends SIGKILL to PID when, for two readings in a row, reclaimable memory (free + inactive + speculative +
purgeable pages) is under --min-gb, the compressor holds more than --max-compressed-gb, or swap in use grew by
more than --max-swap-growth-gb since the start. It exits when PID is gone. A load that wires most of a Mac's
memory can stall macOS until its watchdog restarts the machine; this stops the load first.
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import time

GIB = 2**30


def _out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout


def read():
    """(reclaimable bytes, compressor bytes, swap used bytes)."""
    text = _out("vm_stat")
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    pages = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(.+?):\s+(\d+)\.", text, re.M)}
    free = sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    comp = pages.get("Pages occupied by compressor", 0)
    swap = 0.0
    m = re.search(r"used = ([\d.]+)([MGK])", _out("sysctl", "-n", "vm.swapusage"))
    if m:
        swap = float(m.group(1)) * {"K": 2**10, "M": 2**20, "G": 2**30}[m.group(2)]
    return free * page, comp * page, swap


def check(avail, comp, swap, swap0, min_gb, max_comp_gb, max_swap_gb):
    """The rule that fires for one reading, or None."""
    if avail < min_gb * GIB:
        return f"reclaimable {avail / GIB:.1f} GiB under {min_gb:.0f} GiB"
    if comp > max_comp_gb * GIB:
        return f"compressor holds {comp / GIB:.1f} GiB, over {max_comp_gb:.0f} GiB"
    if swap - swap0 > max_swap_gb * GIB:
        return f"swap used grew by {(swap - swap0) / GIB:.1f} GiB since start, over {max_swap_gb:.0f} GiB"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int)
    ap.add_argument("--min-gb", type=float, default=45.0)
    ap.add_argument("--max-compressed-gb", type=float, default=20.0)
    ap.add_argument("--max-swap-growth-gb", type=float, default=2.0)
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    avail, comp, swap0 = read()
    print(f"[memguard] reclaimable {avail / GIB:.1f} GiB, compressor {comp / GIB:.1f} GiB, "
          f"swap used {swap0 / GIB:.1f} GiB", flush=True)
    if a.show or not a.pid:
        return 0
    low = 0
    while True:
        time.sleep(a.poll)
        try:
            os.kill(a.pid, 0)
        except OSError:
            print("[memguard] watched process is gone; exiting", flush=True)
            return 0
        avail, comp, swap = read()
        why = check(avail, comp, swap, swap0, a.min_gb, a.max_compressed_gb, a.max_swap_growth_gb)
        low = low + 1 if why else 0
        if low >= 2:
            print(f"[memguard] {why}: killing {a.pid}", flush=True)
            try:
                os.kill(a.pid, signal.SIGKILL)
            except OSError:
                pass
            return 3


if __name__ == "__main__":
    sys.exit(main())
