"""Run icecuber per sample with timeout; record wall time, peak working set (Windows API), exit code."""
import ctypes, ctypes.wintypes as wt, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

build, depth, workers, timeout = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
samples = range(int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else range(172)
os.chdir(build)

class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
psapi = ctypes.WinDLL("psapi")

def peak_mb(handle):
    pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
    psapi.GetProcessMemoryInfo(wt.HANDLE(int(handle)), ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize / 2**20

def run(i):
    out = open(f"store/tmp/{i}_{depth}_out.txt", "w"); err = open(f"store/tmp/{i}_{depth}_err.txt", "w")
    t = time.time()
    p = subprocess.Popen(["./run.exe", str(i), str(depth)], stdout=out, stderr=err)
    status = "ok"
    try:
        p.wait(timeout=timeout)
        if p.returncode != 0: status = f"exit{p.returncode}"
    except subprocess.TimeoutExpired:
        status = "timeout"
        mem = peak_mb(p._handle); p.kill(); p.wait()
        return {"sample": i, "status": status, "secs": round(time.time() - t, 1), "peak_mb": round(mem)}
    return {"sample": i, "status": status, "secs": round(time.time() - t, 1), "peak_mb": round(peak_mb(p._handle))}

t0 = time.time()
with ThreadPoolExecutor(workers) as pool:
    results = list(pool.map(run, samples))
json.dump(results, open(f"store/runs_depth{depth}.json", "w"), indent=0)
print(f"depth {depth}: {len(results)} samples in {time.time() - t0:.0f}s wall with {workers} workers;",
      "statuses:", {s: sum(r['status'] == s for r in results) for s in set(r['status'] for r in results)})
secs = sorted(r["secs"] for r in results); mems = sorted(r["peak_mb"] for r in results)
q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
print("secs p50/p90/max:", q(secs, .5), q(secs, .9), secs[-1], "| peak MB p50/p90/max:", q(mems, .5), q(mems, .9), mems[-1])
