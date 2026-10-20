"""E2b - Qwen3.8-27B (xhigh) accuracy versus thinking budget, with a Wave-1 canary (MODE="canary").

Kaggle 4xL4, offline, commit runs only; never submits. Writes e2b_results.json and e2b_traces.jsonl.

Plan v3 (notes/e2b_qwen_budget_curve.md, amended 2026-10-18 before any run):
- Wave 1, MODE="canary" (<= 70 min, FP8 KV + MTP-2): startup (C0); a ~1-minute endpoint and prefix-cache
  micro-probe (C1); the 18 outputs of the "qwen_only" stratum (12 tasks, incl. 3dc255db) in one parallel batch through
  the exact Wave-2 path. Optional extras, off by default (E2B_CANARY_STRESS / _LOW_RERUN / _PHASE_B / _MTP_CHECK):
  a 20 x 44k-token stress test, the 13 E1 low-effort prompts that came back empty, a BF16-KV restart with next-token
  probes, and an MTP calibration check. Verdicts per check in results["canary"]["verdict"].
- Wave 2, MODE="full" (150 min): one xhigh request per test output (32 tasks / 51 outputs in DESIGN, or the 33 that
  Wave 1 did not cover), natural answer within GENERATION_CAP tokens, then a greedy forced answer from the first B
  reasoning tokens for every budget B below the reasoning length.
Answers are the last grid that is not an echo of the test input or a training grid (K12). An early natural stop
without a usable grid gets one fresh sample in the tail of the run, recorded separately as attempt 1 (K13).
Infrastructure (weight check, wheel install, server ladder) is copied from E1 (kernels/e1-qwen-throughput).

Local testing: E2B_SERVER=<url> (and E2B_SERVER_B=<url> for the canary's restarted server) skips install and server
start; other E2B_* variables override paths, deadlines, budgets and the design (see tests/test_e2b_harness.py).
"""
import array
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from multiprocessing import Pool

START = time.time()
ENV = os.environ.get
MODE = ENV("E2B_MODE", "canary")                      # "full" = Wave 2, "canary" = Wave 1
CANARY = MODE == "canary"
OUT_DIR = ENV("E2B_OUT_DIR", "/kaggle/working")
EXTERNAL_SERVER = ENV("E2B_SERVER")
EXTERNAL_SERVER_B = ENV("E2B_SERVER_B")             # canary tests only: stands in for the restarted server
PORT = 8000
SERVER = {"url": EXTERNAL_SERVER or f"http://127.0.0.1:{PORT}", "process": None, "config": None}
GLOBAL_DEADLINE = START + float(ENV("E2B_GLOBAL_MINUTES", "70" if CANARY else "150")) * 60
FINISH_RESERVE = float(ENV("E2B_FINISH_RESERVE_SECONDS", "300"))   # kept for summary, save and cleanup
SERVER_START_SECONDS = 20 * 60
INSTALL_SECONDS = 15 * 60
GENERATION_CAP = int(ENV("E2B_GENERATION_CAP", str(52 * 1024)))   # completion tokens: thinking + answer
LOW_GENERATION_CAP = int(ENV("E2B_LOW_GENERATION_CAP", "49152"))   # E1's cap, for the low-effort re-runs
BUDGETS = sorted(int(x) for x in ENV("E2B_BUDGETS", "8192,16384,24576,32768,49152").split(","))
ANSWER_TOKENS = int(ENV("E2B_ANSWER_TOKENS", "3072"))   # forced answers; the largest answer of the 51 (a 30x30 grid)
                                                        # is 2,700 Qwen tokens; generation also stops on end-of-sequence ids
CONCURRENCY = int(ENV("E2B_CONCURRENCY", "20" if CANARY else "30"))   # --max-num-seqs and client pool; Wave 2: 30 (owner)
# longest prompt (exact, Qwen tokenizer + chat template): 7,607 tokens in Wave 1 -> 60,855 with the 53,248 cap, so E1's
# 65,536 fits; 22,007 tokens over all 51 outputs (d8e07eb2) -> 75,255, so Wave 2 needs 81,920
MAX_MODEL_LEN = int(ENV("E2B_MAX_MODEL_LEN", "65536" if CANARY else "81920"))
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}   # = Qwen3.8-27B generation_config.json and E1
MODEL = "qwen"
SERVER_CONFIG = ENV("E2B_SERVER_CONFIG", "fp8_mtp")   # Wave 2's first choice; set from the Wave-1 verdict
RETRY_EARLY_TOKENS = int(ENV("E2B_RETRY_EARLY_TOKENS", "25000"))  # K13: only natural stops shorter than this
RETRY_TOKENS_PER_SECOND = 25.0                         # K13: per-request speed used to size a tail retry (E1: 26-30)
RETRY_MIN_TOKENS = int(ENV("E2B_RETRY_MIN_TOKENS", "4096"))
# canary steps run only with this many minutes left before new work stops
GATES = {name: float(ENV(f"E2B_GATE_{name.upper()}", str(default))) for name, default in
         {"stress": 60, "phase_b": 25, "bf16_stress": 20, "resample": 30, "scoring": 2}.items()}
SKIP_OUTPUTS = set(filter(None, ENV("E2B_SKIP_OUTPUTS", "" if CANARY else "136b0064_0,16de56c4_0,16de56c4_1,1ae2feb7_0,1ae2feb7_1,1ae2feb7_2,31f7f899_0,35ab12c3_0,3dc255db_0,4a21e3da_0,4a21e3da_1,7491f3cf_0,898e7135_0,8e5c0c38_0,8e5c0c38_1,e376de54_0,f931b4a8_0,f931b4a8_1").split(",")))   # Wave 2: the 18 outputs Wave 1 measured

# Pre-registered in analysis/2026-10-18/e2b_design.json (seed 20261018): strata by
# (ARC Prize Qwen3.8 xhigh solved the task?) x (NVARC solved it in >= 2 of 3 runs?).
DESIGN = {
    "qwen_only": ["136b0064", "16de56c4", "1ae2feb7", "31f7f899", "35ab12c3", "3dc255db", "4a21e3da", "7491f3cf",
                  "898e7135", "8e5c0c38", "e376de54", "f931b4a8"],
    "both": ["2ba387bc", "2d0172a1", "58f5dbd5", "7c66cb00", "bf45cf4b", "d8e07eb2"],
    "nvarc_only": ["36a08778", "38007db0", "3a25b0d8", "53fb4810", "71e489b6", "8b9c3697"],
    "neither": ["21897d95", "247ef758", "332f06d7", "88bcf3b4", "8b7bacbf", "b6f77b65", "da515329", "e12f9a14"],
}
if ENV("E2B_DESIGN_JSON"):
    DESIGN = json.load(open(ENV("E2B_DESIGN_JSON")))["design"]
STRATUM_ORDER = ["qwen_only", "both", "nvarc_only", "neither"]
# Wave 1: the whole qwen_only stratum (12 tasks, 18 outputs, incl. 3dc255db which E1 solved at xhigh) in one batch;
# optional extra: the 13 E1 low-effort outputs whose natural reply had empty content.
CANARY_TASKS = json.loads(ENV("E2B_CANARY_TASKS", "null")) or DESIGN["qwen_only"]
# Wave-1 extras: the MTP self-check (~3 min, no restart) is on (owner, 2026-10-18); the slow ones are off
CANARY_EXTRA_DEFAULTS = {"stress": "0", "low_rerun": "0", "phase_b": "0", "mtp_check": "1"}
CANARY_EXTRAS = {name: ENV(f"E2B_CANARY_{name.upper()}", default) == "1"
                 for name, default in CANARY_EXTRA_DEFAULTS.items()}
CANARY_LADDER = ENV("E2B_CANARY_LADDER", "0") == "1"   # Wave 1 falls back to slower server configs only if set
E1_EMPTY_LOW = json.loads(ENV("E2B_E1_EMPTY_LOW", json.dumps(
    ["13e47133_0", "13e47133_1", "8f215267_0", "65b59efc_0", "58490d8a_0", "291dc1e1_0", "4a21e3da_1", "446ef5d2_0",
     "446ef5d2_1", "800d221b_0", "b6f77b65_0", "b6f77b65_1", "b6f77b65_2"])))
STRESS_CONTEXT = int(ENV("E2B_STRESS_CONTEXT", "44000"))
STRESS_DECODE = int(ENV("E2B_STRESS_DECODE", "512"))
SCORED_TRACES = int(ENV("E2B_SCORED_TRACES", "3"))   # traces probed by the MTP check (~1 min each)
PROBE_TOPK = 20                # next-token log-probabilities per probe (= sampling top-k)
PROBES_PER_BLOCK = 4
PROBE_LIMIT = int(ENV("E2B_PROBE_LIMIT", "240"))   # probed positions per trace
PROBE_THREADS = 8

# Pre-registered Wave-1 thresholds (judgment calls, fixed before the run)
SPEED_FULL = 22.0              # tok/s per request, 18-20 running: all 51 outputs would fit in one 150-min Wave 2
SPEED_PARTIAL = 15.0           # the 33 outputs Wave 1 did not cover fit in one 150-min Wave 2
PREFIX_HIT_MIN = 0.80          # share of block-aligned prefix tokens served from the cache
FP8_TOP1_DISAGREE_MAX = 0.02   # FP8 vs BF16 top-1 disagreement must stay below this and below 3x the BF16 floor
MTP_Z_MAX = 4.0                # calibration of sampled tokens against the target distribution
MTP_OUT_OF_SUPPORT_MAX = 0.005
STOP_EOS_MIN_PROB = 1e-3       # an end-of-sequence sampled where the target gave it less than this is suspicious

REFERENCE_HASHES = {'.gitattributes': ('52373fe24473b1aa44333d318f578ae6bf04b49b', False),
 'LICENSE': ('f938136e3adacfd92be087f6e113b5d6d97f678f', False),
 'README.md': ('1e511f54d9bff1cbd905b8f4fcf7c15e0566bcec', False),
 'chat_template.jinja': ('c0c686f9c38d70d179fb7b5f5aa7530bc913dda3', False),
 'config.json': ('e66d0dcb2d8066e724407f0ded85b6c3c5cb213a', False),
 'crc32.txt': ('984de0688c1f1f2cab88be6c05ef6a4c64a16efb', False),
 'generation_config.json': ('023756cfadf88e5bf69eefeee3e172f38c448d64', False),
 'layers-0.safetensors': ('07f700e293baeaf3cd4240c3df1a948c4403f16961ea7979e86c8d6a9f8fd466', True),
 'layers-1.safetensors': ('35840b5d452c6e438d000e5c1d8d1bc793d257394404689b8f9424749eee8edc', True),
 'layers-10.safetensors': ('ab5fbc076ccd6514aba3ab67a0ac1d6701ad395d40cccc0086cf0284ef5d68c9', True),
 'layers-11.safetensors': ('076b4ba44e9311c8fb8fdc0045f8ce9fd0c75584ade4e95510056b7db4b7ec61', True),
 'layers-12.safetensors': ('86d8ec0b8fc8e3ffbdfd667b97050533ddf5a4d273b4fe1190a4335542c52829', True),
 'layers-13.safetensors': ('71dd986134f4338a7b8290ed24993ad34a0f77b76a4cc060fe6403e36dcdda5b', True),
 'layers-14.safetensors': ('95b285915cba994917b527030874227382ea3421dc7f47d804c0ca5851f039fb', True),
 'layers-15.safetensors': ('1e87d61e77d2b802f796ab8a049b1119648c9b70d2ba1067f456e5a04449cfc3', True),
 'layers-16.safetensors': ('8bcdbf4e2c7a8dda3043c4453a476b30a582d58aabfaa49b2829a8b66a664acb', True),
 'layers-17.safetensors': ('571cea44717878cc8cbbfbd544acfe2d155f5b963fbf5dc67b3fa96afe840a1b', True),
 'layers-18.safetensors': ('d8700627ca2267fb7beb5d398d6a659a9bfeeb2af76f10e6827b1e4359d59286', True),
 'layers-19.safetensors': ('2b24cfb752bbed959c614d7fd85412ee27ab2ac1f47deef5d09d0592781400e4', True),
 'layers-2.safetensors': ('32e63c6455ebfa10b4c36af2878eefcb6f8ccf8e947a62575444dc412c38ac1a', True),
 'layers-20.safetensors': ('52fd00c68d4f1df96ba701290c04237257ebb832879bb0b6a629525809d84a64', True),
 'layers-21.safetensors': ('e3c29dd949808c13116d853ce4b0f96cb1238fc0cb6999ab76735deef6bda77a', True),
 'layers-22.safetensors': ('63446546e3e09c2394fc51855f4e390cb47f896bb8b744f3a210c3159a3ccaf2', True),
 'layers-23.safetensors': ('4166ed11d0329985f9813ba6a70474ea9f5aeff3d97db3d7b2e81185bd41a996', True),
 'layers-24.safetensors': ('720bdcfe12b6627bed29feda9c96256e15c20602704669d05097668a9f03dd45', True),
 'layers-25.safetensors': ('1b188e7e4e8ae6f5d753c597f61d86c1593495de4307c273d8dda9946ec48bb4', True),
 'layers-26.safetensors': ('ad8c3e3d4b79dfedad674318ee4b150b2cd78b56747c7c8d88a65818109a545d', True),
 'layers-27.safetensors': ('8d63f461430045960f27a22abf685bfc7445fffbb24764e4a7fa993ba7edac08', True),
 'layers-28.safetensors': ('f78557cda66107ce25f8c5ecde2f83da874b3bf7c50381e062e14e7294a5b64d', True),
 'layers-29.safetensors': ('09f264d6fdddab0fb5ecce18034a9a01944d15118147c97058fba101a60f8af1', True),
 'layers-3.safetensors': ('302f9af90bb683a8be9e96d124b470a2eddee6612c95c39a8e93f26eb654563d', True),
 'layers-30.safetensors': ('54afe4fc7262ee597d4d9b80d2d6fe8ae501846ff124334b575bed4c6850ed97', True),
 'layers-31.safetensors': ('2779338203d0715ca323ac0b7fdbb0d450ce2bd1694be395a211a02ade3f34d9', True),
 'layers-32.safetensors': ('f4af8893594458b6cdb074ef20f9accb708361fe904012465990d09e74994509', True),
 'layers-33.safetensors': ('8f038505b9fc7d0b31ca976c728b56028ec28390a15ca0410f00df18d3abc1a4', True),
 'layers-34.safetensors': ('0b28f43cc4d3ae50e37eb3c2ce12a6e181b1c7586a27d5a05c6a3367f08286c9', True),
 'layers-35.safetensors': ('535b61b9eabbcda5de20e21d2d46fb52528cc9c1f8fac38920382ea2f1030837', True),
 'layers-36.safetensors': ('2babd209cafbe12a6e375ff6e7a1029f36ee8226f2a9babf6646630f31dd3fb8', True),
 'layers-37.safetensors': ('651cae579808983fefec954db6e2ac8c3f98bfb038ff1d50aef0505ba7394e65', True),
 'layers-38.safetensors': ('1c60932dec650cc7679121eaa4d90b8d10a600bf58e23b0784588a339469dd0a', True),
 'layers-39.safetensors': ('b0c7df4d51b99637ff4ea35eebf7eb134db592eb943e3ccde921729f33949058', True),
 'layers-4.safetensors': ('b7f367125cdb4b3c3920d1d3ed1ba0d73e464c3e3a92dbd1c195658cb9200afd', True),
 'layers-40.safetensors': ('6908f1ab1a3d7828a566099ecf393582bec988d0f82f6141848942d1494b0321', True),
 'layers-41.safetensors': ('21ee5d9842074888bd9fdffa875d1f29f8c77f1f5ccbb8f53becb188e1749caa', True),
 'layers-42.safetensors': ('565379d4291c06cdf9a4f66d5d21385848a1e5ab17b55fea6c1c8e544f8498f0', True),
 'layers-43.safetensors': ('4bb8c0a4fadda1f1d66ef6f0dde5a5a94001d04af1842e42009833aff70bf416', True),
 'layers-44.safetensors': ('14339304cd520a8673f179cb8352c36fbebe184f15309aee2a79afd2d4476fef', True),
 'layers-45.safetensors': ('7a076aca542f937cc87dec92ab49fd782eae234642b40bc706a6108b3dff2c2a', True),
 'layers-46.safetensors': ('d82d472cfc4792012934467b90c5e0242df4867a430dd651d13cdee72b7c6645', True),
 'layers-47.safetensors': ('a83fc757fb11bc50ed3a0c9998b2b2f55c3b6a07598ed458bdbece4285ffaf1f', True),
 'layers-48.safetensors': ('f6aa126d006c7d976c20b1330c118b42cf3bbe8a7d216bb14f2240d5c49bc72f', True),
 'layers-49.safetensors': ('7ed54c375407c2baec8cfabe8336f8d3782246848298bb232ac2582113676c69', True),
 'layers-5.safetensors': ('ebbc2c4bd2b98877caafa7073b6ed732a0284eb82269cf6d21710e245af5837a', True),
 'layers-50.safetensors': ('73825e1f056c3de53276d3c65743e62b67bf3ca082cf7077ecba1ffef18e9bf1', True),
 'layers-51.safetensors': ('b6abd8b62b5c4b7beca8cdccd306065be2192ef42491c587ca019d971ed86a1f', True),
 'layers-52.safetensors': ('6251d51e6fbec6f463ca875fcbe852e07c5025145affe9af053a04fbdc37288f', True),
 'layers-53.safetensors': ('a9f2f43b4978bba2f755c6d2eb39f8561965bc3c1b2fd1073bb363aff11a9b8c', True),
 'layers-54.safetensors': ('f0246c9974a4b1207f8f5d05a09c54c50ea61fbfd2dc6480d2b76d3647ece292', True),
 'layers-55.safetensors': ('649c400495616cf888b7c52e538113610a36265c531d84bff484f8149c157405', True),
 'layers-56.safetensors': ('eb0a8139a36138639a37219c158b9415412b68d316235061a72e57da5509c188', True),
 'layers-57.safetensors': ('d7616ad33f9256342573ff85b3f2a0e368dd120257c0c7158564587036119d95', True),
 'layers-58.safetensors': ('a8dff0e37d0e3903cc29711b935c2865ccd38bd930e7487ae2f4bedbd18ff185', True),
 'layers-59.safetensors': ('573ed65fd455ec9bd811e95946ea422e08ac36860fdff6968a6d108263a54175', True),
 'layers-6.safetensors': ('2fea2aaa61d566ba8af27ee89d29d9ee9f1c7f6fbe692772d9ba61fc45109ef6', True),
 'layers-60.safetensors': ('9a19c30b190bf552eb424af16103f610bcd944fb276b3275eb7c73849799b7de', True),
 'layers-61.safetensors': ('ff744debd4dd0eef450ed24473df57680db404914302e7147a3b72154131f4a0', True),
 'layers-62.safetensors': ('d9b3b9e472f78bcadf62c446084833bb549faff9e730b21219f1f80d583eff23', True),
 'layers-63.safetensors': ('59ba4a3af5e6bc2008c2d6b5d9be8eeaf255cddc0aaf8a0d9583b496bb2e3ae0', True),
 'layers-7.safetensors': ('f2e0137e878016a7afdb2314972e0cbbe2461a67b00eb1d691b4de8ea2665da8', True),
 'layers-8.safetensors': ('1721b7bcd730891c224b70a7b6147e44a574a2d6c4d924760acf97728249c92c', True),
 'layers-9.safetensors': ('0a21e07065b5bb04adc339300dea1872cc48ab8eab3b02df092f7cbc67c8d6f6', True),
 'merges.txt': ('a494e019ca1502219fd0128658b979e5f05ae8e8', False),
 'model.safetensors.index.json': ('0ecc7a25b5d40e6f0587a80c5300a92ad3e5cf22', False),
 'mtp.safetensors': ('e5e4464a3793cc261de536592830bca40e7f3af159ed038c358f5660917cf43b', True),
 'outside.safetensors': ('ddff1d6665a2b39f2612fce0ef955e2436724c565bfbcbc127c7ffd078b698ff', True),
 'preprocessor_config.json': ('2ea84a437d448ff71b08df68fdd949d5cc4ebb64', False),
 'safetensors-md5sum.txt': ('e69de29bb2d1d6434b8b29ae775ad8c2e48c5391', False),
 'tokenizer.json': ('0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3', True),
 'tokenizer_config.json': ('5de744b3fca2129d7186979ae47c06be33903243', False),
 'video_preprocessor_config.json': ('3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe', False),
 'vocab.json': ('0aa0ce0658d60ac4a5d609f4eadb0e8e43514176', False)}  # Qwen/Qwen3.8-27B-FP8 @ 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a (HF API)

results = {"started": START, "mode": MODE, "config": {}, "events": [], "requests": [], "metrics": [], "errors": [],
           "server": {}, "canary": {}}
results_lock = threading.Lock()
SERVER_DEAD = threading.Event()
# owner's abort rules, enforced inside the run (Kaggle cannot cancel a session from the API without its session id)
ABORT = {"reason": None}
FORCED_STATS = {"total": 0, "cut": 0}
STALL_SECONDS = float(ENV("E2B_STALL_SECONDS", "300"))   # no generated token for this long while requests run
CAP_FAILURE_MIN, CAP_FAILURE_SHARE = 10, 0.5               # most forced answers ending at the cap: stop ids failing


def log(message):
    line = f"[{time.time() - START:7.1f}s] {message}"
    print(line, flush=True)
    with results_lock:
        results["events"].append(line)


def save():
    with results_lock:
        text = json.dumps(results, indent=1)
    with open(os.path.join(OUT_DIR, "e2b_results.json"), "w") as handle:
        handle.write(text)


def append_trace(record):
    with results_lock:
        with open(os.path.join(OUT_DIR, "e2b_traces.jsonl"), "a") as handle:
            handle.write(json.dumps(record) + "\n")


def find_one(pattern):
    matches = sorted(glob.glob(pattern, recursive=True))
    if not matches:
        raise FileNotFoundError(pattern)
    return matches[0]


def command_output(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()[-1500:]
    except Exception as error:
        return f"unavailable: {error!r}"[:200]


def machine_facts():
    return {"nproc": command_output(["nproc"]), "memory": command_output(["free", "-g"]),
            "disk": command_output(["df", "-h", "/kaggle/working", "/tmp"]),
            "gpus": command_output(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                                    "--format=csv,noheader"])}


def stop_new_work():
    return GLOBAL_DEADLINE - FINISH_RESERVE


def seconds_left():
    return stop_new_work() - time.time()


# ---------------- weight verification (from E1) ----------------

def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(16 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1_of(path):
    with open(path, "rb") as handle:
        content = handle.read()
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def check_one_file(job):
    relative_path, expected_hash, is_lfs, model_dir = job
    full_path = os.path.join(model_dir, relative_path)
    if not os.path.exists(full_path):
        return relative_path, "missing"
    actual = sha256_of(full_path) if is_lfs else git_blob_sha1_of(full_path)
    return relative_path, "ok" if actual == expected_hash else "MISMATCH"


def verify_weights(model_dir):
    jobs = [(path, expected, is_lfs, model_dir) for path, (expected, is_lfs) in REFERENCE_HASHES.items()]
    with Pool(16) as pool:
        outcomes = pool.map(check_one_file, jobs)
    return len(jobs), [(path, status) for path, status in outcomes if status != "ok"]


# ---------------- vLLM environment and server (from E1; install dir moved out of /kaggle/working) ----------------

# Only these two PyPI wheels are taken from the keithtyser/taaf-duck-qwen38-serving-v1 dataset (licence "unknown"),
# and only if their SHA-256 equals PyPI's published digest (checked 2026-10-16). Nothing else in it is read.
VERIFIED_EXTRA_WHEELS = {
    "transformers-5.8.0-py3-none-any.whl": "e9d2cae6d195a7e1e05164c5ebf26142a7044e4dc4267274f4809204f92827e4",
    "huggingface_hub-1.5.0-py3-none-any.whl": "c9c0b3ab95a777fc91666111f3b3ede71c0cdced3614c553a64e98920585c4ee",
}


def choose_site_dir():
    """Outside /kaggle/working when /tmp has room, so a crash cannot leave ~7 GB of wheels as notebook output."""
    try:
        if shutil.disk_usage("/tmp").free > 20 * 2**30:
            return "/tmp/vllm-site-packages"
    except OSError:
        pass
    return "/kaggle/working/vllm-site-packages"


SITE_DIR = choose_site_dir()


def verified_extra_wheels():
    found = []
    for name, expected in VERIFIED_EXTRA_WHEELS.items():
        matches = glob.glob(f"/kaggle/input/**/serving_wheels/{name}", recursive=True)
        if not matches:
            results["errors"].append(f"extra wheel missing: {name}")
            continue
        actual = sha256_of(matches[0])
        results.setdefault("extra_wheels", {})[name] = "ok" if actual == expected else f"MISMATCH {actual}"
        if actual == expected:
            found.append(matches[0])
    return found


def server_environment():
    env = dict(os.environ)
    env.update({"PYTHONPATH": SITE_DIR, "USE_TF": "0", "TRANSFORMERS_NO_TF": "1",
                "TRANSFORMERS_NO_TORCHVISION": "1", "VLLM_NO_USAGE_STATS": "1",
                "LIBRARY_PATH": "/usr/local/nvidia/lib64:" + os.environ.get("LIBRARY_PATH", "")})
    return env


def install_vllm(wheelhouse_dir, extra_wheels):
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", wheelhouse_dir,
                    "--requirement", os.path.join(wheelhouse_dir, "requirements.lock"), "--target", SITE_DIR,
                    "--upgrade", "--ignore-installed", "--only-binary", ":all:", "--no-compile",
                    "--disable-pip-version-check", "--no-warn-conflicts", "-q"], check=True, timeout=INSTALL_SECONDS)
    if extra_wheels:
        for pattern in ("transformers", "transformers-*.dist-info", "huggingface_hub", "huggingface_hub-*.dist-info"):
            for path in glob.glob(os.path.join(SITE_DIR, pattern)):
                shutil.rmtree(path, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", SITE_DIR,
                        "--upgrade", "--force-reinstall", "--no-compile", "--disable-pip-version-check", "-q",
                        *extra_wheels], check=True, timeout=INSTALL_SECONDS)
    versions = subprocess.run([sys.executable, "-c",
                               "import vllm, torch, transformers; "
                               "print(vllm.__version__, torch.__version__, transformers.__version__)"],
                              capture_output=True, text=True, env=server_environment(), timeout=300)
    results["env_versions"] = versions.stdout.strip() or versions.stderr[-300:]


def server_is_ready():
    try:
        with urllib.request.urlopen(f"{SERVER['url']}/v1/models", timeout=5) as response:
            return response.status == 200
    except Exception:
        return False


MTP = ["--speculative-config", '{"method": "qwen3_5_mtp", "num_speculative_tokens": 2}']
SERVER_CONFIGS = {                         # name -> extra vLLM flags (the first four are E1's option ladder)
    "fp8_mtp": ["--kv-cache-dtype", "fp8", "--language-model-only", *MTP],
    "fp8": ["--kv-cache-dtype", "fp8", "--language-model-only"],
    "fp8_vision": ["--kv-cache-dtype", "fp8"],
    "bf16_vision": [],
    "bf16_mtp": ["--kv-cache-dtype", "auto", "--language-model-only", *MTP],   # Wave-1 A/B arm (BF16 KV cache)
    "bf16": ["--kv-cache-dtype", "auto", "--language-model-only"],
}
SERVER_OPTION_LADDER = [SERVER_CONFIGS[name] for name in ("fp8_mtp", "fp8", "fp8_vision", "bf16_vision")]
LADDERS = {"fp8_mtp": ["fp8_mtp", "fp8", "fp8_vision", "bf16_vision"], "bf16_mtp": ["bf16_mtp", "bf16", "bf16_vision"]}
CAPACITY_PATTERNS = {
    "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
    "max_concurrency": r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x",
    "block_size": r"Setting attention block size to (\d+) tokens",
    "kv_memory_gib": r"Available KV cache memory: ([\d.]+) GiB",
    "model_memory_gib": r"Model loading took ([\d.]+) GiB",
    "attention_backend": r"Using (\w+) attention backend",
    "linear_kernel": r"Selected (\w+) for Fp8LinearMethod",
    "mamba_cache_mode": r"Mamba cache mode is set to '(\w+)'",
    "padding_layers": r"Add (\d+) padding layers",
}


def capacity_from_log(log_path):
    """K10: the startup facts that decide concurrency, read from the vLLM log right after the server is ready."""
    text = open(log_path, errors="replace").read()
    facts = {}
    for name, pattern in CAPACITY_PATTERNS.items():
        found = re.findall(pattern, text)
        if found:
            value = found[-1].replace(",", "")
            facts[name] = float(value) if re.fullmatch(r"[\d.]+", value) else value
    return facts


# usage.prompt_tokens_details.cached_tokens per request: prefix-cache hits without serialising requests (output only)
OPTIONAL_FLAGS = ["--enable-prompt-tokens-details"]


def start_server(model_dir, extra_args, attempt_number, optional=len(OPTIONAL_FLAGS)):
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
               "--model", model_dir, "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
               "--tensor-parallel-size", "4", "--max-model-len", str(MAX_MODEL_LEN),
               "--gpu-memory-utilization", "0.90", "--max-num-seqs", str(CONCURRENCY),
               "--reasoning-parser", "qwen3", "--generation-config", "vllm", "--enable-prefix-caching",
               *OPTIONAL_FLAGS[:optional], *extra_args]
    log_path = os.path.join(OUT_DIR, f"vllm_server_{attempt_number}.log")
    process = subprocess.Popen(command, env=server_environment(), stdout=open(log_path, "w"),
                               stderr=subprocess.STDOUT, start_new_session=True)
    deadline = min(time.time() + SERVER_START_SECONDS, GLOBAL_DEADLINE)
    while time.time() < deadline:
        log_text = open(log_path, errors="replace").read()
        if process.poll() is not None or "EngineCore failed" in log_text:
            results["errors"].append(f"server attempt {attempt_number} failed: " + log_text[-1500:])
            process.kill()
            subprocess.run(["pkill", "-f", "vllm.entrypoints"], check=False)
            time.sleep(15)
            return None, log_path
        if server_is_ready():
            return process, log_path
        time.sleep(10)
    process.kill()
    subprocess.run(["pkill", "-f", "vllm.entrypoints"], check=False)
    return None, log_path


def start_with_ladder(model_dir, first_config, phase, reserve_minutes):
    """Try the ladder that starts with `first_config`; record which config came up and its capacity. Wave 1 tries only
    `first_config` (fp8_mtp): a slower fallback could not finish its 18 traces in 70 min, so it stops early instead."""
    ladder = [first_config] if CANARY and phase == "A" and not CANARY_LADDER else LADDERS.get(first_config, [first_config])
    for name in ladder:
        if time.time() > GLOBAL_DEADLINE - reserve_minutes * 60:
            log("not enough time left to try another server option")
            break
        t0 = time.time()
        attempt = len(results["server"])
        process, log_path = start_server(model_dir, SERVER_CONFIGS[name], attempt)
        if process is None and "unrecognized arguments" in open(log_path, errors="replace").read():
            attempt += 1                                  # this vLLM lacks the optional flag: same config without it
            process, log_path = start_server(model_dir, SERVER_CONFIGS[name], attempt, optional=0)
        entry = {"phase": phase, "config": name, "flags": SERVER_CONFIGS[name], "seconds": time.time() - t0,
                 "started": process is not None, "log": os.path.basename(log_path)}
        if process is not None:
            entry["capacity"] = capacity_from_log(log_path)
        results["server"][f"{phase}:{attempt}:{name}"] = entry
        log(f"server {name} ({phase}) {'up' if process else 'failed'} after {entry['seconds']:.0f}s "
            f"{entry.get('capacity', '')}")
        if process is not None:
            SERVER.update({"process": process, "config": name, "capacity": entry["capacity"]})
            SERVER_DEAD.clear()
            return name
    return None


def stop_server():
    if SERVER.get("process") is not None:
        SERVER["process"].kill()
    subprocess.run(["pkill", "-f", "vllm.entrypoints"], check=False)
    for _ in range(12):                                  # wait until the GPUs are released
        used = command_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        if all(part.strip().isdigit() and int(part) < 2000 for part in used.split("\n") if part.strip()):
            break
        time.sleep(10)
    SERVER["process"] = None


def abort(reason):
    """Record the reason, stop issuing requests, and stop the vLLM server so in-flight requests end at once; the run
    then saves its results and exits, which ends the Kaggle session."""
    with results_lock:
        if ABORT["reason"] is not None:
            return
        ABORT["reason"] = reason
        results["abort"] = {"reason": reason, "t": round(time.time() - START, 1)}
    log(f"ABORT: {reason}")
    SERVER_DEAD.set()
    if SERVER.get("process") is not None:
        threading.Thread(target=stop_server, daemon=True).start()


def stall_check(row, state, now):
    """True when no token has been generated for STALL_SECONDS while requests are running."""
    tokens = row.get("generation_tokens_total")
    if tokens is None:
        return False
    if tokens > state.get("tokens", -1) or not row.get("num_requests_running"):
        state.update(tokens=tokens, t=now)
        return False
    return now - state.get("t", now) > STALL_SECONDS


def check_forced(entry, key):
    """Abort rules for forced answers: a '</think>' leaked into the prefix, or most answers ending at the cap."""
    if entry.get("think_end_count") not in (None, 1):
        abort(f"leak: the forced prefix of {key} contains {entry['think_end_count']} '</think>' tokens")
    with results_lock:
        FORCED_STATS["total"] += 1
        FORCED_STATS["cut"] += entry.get("finish_reason") == "length"
        total, cut = FORCED_STATS["total"], FORCED_STATS["cut"]
    if total >= CAP_FAILURE_MIN and cut >= CAP_FAILURE_SHARE * total:
        abort(f"{cut} of {total} forced answers ended at the {ANSWER_TOKENS}-token cap: stop ids not working?")


# ---------------- prompts and parsing (prompt identical to E1) ----------------

def grid_json(grid):
    return "[" + ", ".join(json.dumps(row) for row in grid) + "]"


# ARC Prize's public harness (github.com/arcprize/arc-agi-benchmarking, MIT): src/arc_agi_benchmarking/prompts/
# system_prompt.txt filled as in prompt_manager.convert_task_pairs_to_prompt. E1 used the same text with one newline
# fewer before "--End of Training Examples--" (same token count, a different token id).
HARNESS_TEMPLATE = ("You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\n"
                    "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern "
                    "or transformation in the training examples that maps the input to the output, then apply that "
                    "pattern to the test input to give a final output.\n\n"
                    "Respond in the format of the training output examples\n\n"
                    "--Training Examples--\n{training_examples}\n--End of Training Examples--\n\n"
                    "--Test Input--\n{test_input}\n--End of Test Input--\n\nYour response:")


def build_prompt(task, test_index):
    examples = "".join(f"--Example {number}-- \n\n INPUT: \n\n{json.dumps(pair['input'])}\n\n"
                       f"OUTPUT: \n\n{json.dumps(pair['output'])}\n\n" for number, pair in enumerate(task["train"]))
    return HARNESS_TEMPLATE.format(training_examples=examples,
                                   test_input=json.dumps(task["test"][test_index]["input"]))


GRID_PATTERN = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def valid_grid(candidate):
    try:
        grid = json.loads(candidate)
    except ValueError:
        return None
    if (isinstance(grid, list) and grid and all(isinstance(row, list) and row for row in grid)
            and len({len(row) for row in grid}) == 1
            and all(isinstance(v, int) and 0 <= v <= 9 for row in grid for v in row)):
        return grid
    return None


def parse_grid(text):
    """E1's parser: the last valid grid in the text (kept for comparison with parse_answer)."""
    if not text:
        return None
    for candidate in reversed(GRID_PATTERN.findall(text)):
        grid = valid_grid(candidate)
        if grid is not None:
            return grid
    return None


def grid_key(grid):
    return json.dumps(grid, separators=(",", ":"))


def parse_answer(text, task, test_index):
    """K12: the last valid grid that is not an echo. A grid equal to the test input or to a training input is never
    the answer (0 of 1,248 ARC training + evaluation answers are); a grid equal to a training output is used only if
    nothing else is left (27 of 1,076 training answers, 0 of 172 evaluation answers equal one).
    Returns (grid, info) with info = {"echoes_skipped": n, "kind": "clean" | "train_output" | None}."""
    if not text:
        return None, {"echoes_skipped": 0, "kind": None}
    test_input = grid_key(task["test"][test_index]["input"])
    train_inputs = {grid_key(pair["input"]) for pair in task["train"]}
    train_outputs = {grid_key(pair["output"]) for pair in task["train"]}
    skipped, fallback = 0, None
    for candidate in reversed(GRID_PATTERN.findall(text)):
        grid = valid_grid(candidate)
        if grid is None:
            continue
        key = grid_key(grid)
        if key == test_input or key in train_inputs:
            skipped += 1
            continue
        if key in train_outputs:
            skipped += 1
            fallback = fallback or grid
            continue
        return grid, {"echoes_skipped": skipped, "kind": "clean"}
    return fallback, {"echoes_skipped": skipped, "kind": "train_output" if fallback else None}


# ---------------- server calls ----------------

def http_json(path, payload=None, timeout=60.0):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(SERVER["url"] + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def tokenize_text(text):
    return http_json("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False})["tokens"]


def tokenize_chat(messages, effort="xhigh"):
    return http_json("/tokenize", {"model": MODEL, "messages": messages, "add_generation_prompt": True,
                                   "chat_template_kwargs": {"reasoning_effort": effort}})["tokens"]


def detokenize(tokens):
    return http_json("/detokenize", {"model": MODEL, "tokens": tokens})["prompt"]


def chat_request(messages, max_tokens, timeout, with_token_ids, effort="xhigh"):
    payload = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, **SAMPLING,
               "chat_template_kwargs": {"reasoning_effort": effort}}
    if with_token_ids:
        payload["return_token_ids"] = True
    return http_json("/v1/chat/completions", payload, timeout=timeout)


def completion_request(prompt_ids, max_tokens, timeout, **extra):
    payload = {"model": MODEL, "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": 0.0, **extra}
    return http_json("/v1/completions", payload, timeout=timeout)


def infra_class(error):
    """K7: which kind of infrastructure failure an exception is."""
    if isinstance(error, urllib.error.HTTPError):
        return f"http_{error.code}"
    if isinstance(error, TimeoutError) or "timed out" in repr(error):
        return "timeout"
    if isinstance(error, (urllib.error.URLError, ConnectionError)):
        return "connection"
    return "other"


def probe_forcing():
    """Which forced-answer path does this server support? 'token_ids' (exact generated ids, preferred),
    'retokenize' (tokenize the returned reasoning text) or None (natural answers only)."""
    info = {"mode": None}
    try:
        info["think_end_ids"] = tokenize_text("</think>")
        info["open_ids"] = tokenize_text("<think>\n")
        info["close_ids"] = tokenize_text("\n</think>\n\n")
        info["eos_ids"] = [ids[0] for ids in (tokenize_text("<|im_end|>"), tokenize_text("<|endoftext|>"))
                           if len(ids) == 1]
        messages = [{"role": "user", "content": "Answer with the grid [[1]] and nothing else."}]
        prompt_ids = tokenize_chat(messages)
        info["template_opens_think"] = detokenize(prompt_ids[-6:]).rstrip().endswith("<think>")
        info["retokenize_available"] = True
        info["mode"] = "retokenize"
        try:
            reply = chat_request(messages, 64, min(120.0, max(30.0, seconds_left())), with_token_ids=True,
                                 effort="low")
            choice = reply["choices"][0]
            # exact ids are only safe when '</think>' is one token we can find in the generation
            if (reply.get("prompt_token_ids") and isinstance(choice.get("token_ids"), list)
                    and len(info["think_end_ids"]) == 1):
                info["mode"] = "token_ids"
        except urllib.error.HTTPError as error:
            info["token_ids_error"] = f"HTTP {error.code}"
    except Exception as error:
        info["error"] = repr(error)[:300]
    return info


def probe_capabilities():
    """Small requests that tell which optional request fields this server accepts (recorded, never fatal)."""
    ids = tokenize_text("The grid is [[1, 2], [3, 4]].")
    probes = {"prompt_logprobs": {"prompt_logprobs": 2}, "cache_salt": {"cache_salt": "probe"},
              "ignore_eos": {"ignore_eos": True}, "seed": {"seed": 1}, "return_token_ids": {"return_token_ids": True},
              "logprobs_token_ids": {"logprobs": 2, "return_tokens_as_token_ids": True}}
    found = {}
    for name, extra in probes.items():
        try:
            reply = completion_request(ids, 8 if name == "ignore_eos" else 1, 60, **extra)
            choice = reply["choices"][0]
            found[name] = {"prompt_logprobs": bool(choice.get("prompt_logprobs")),
                           "ignore_eos": (reply.get("usage") or {}).get("completion_tokens") == 8,
                           "return_token_ids": isinstance(choice.get("token_ids"), list),
                           "logprobs_token_ids": any(str(token).startswith("token_id:") for token in (
                               ((choice.get("logprobs") or {}).get("top_logprobs") or [{}])[0] or {}))}.get(name, True)
        except Exception as error:
            found[name] = repr(error)[:120]
    return found


def reasoning_ids(work, forcing):
    """(ids of the reasoning that precedes '</think>', how they were obtained), or (None, None).

    Generated ids are used only when the end of thinking is located exactly, or when there is no answer at all
    (cut while thinking, or an end-of-sequence inside the thinking, whose trailing end-of-sequence ids are dropped:
    K2); otherwise the reasoning text is re-tokenised, so a forced answer can never see the model's final answer."""
    generated, end = work.get("token_ids"), forcing.get("think_end_ids") or []
    if (forcing.get("mode") == "token_ids" and work.get("prompt_token_ids") and isinstance(generated, list)
            and len(end) == 1):
        if end[0] in generated:
            return generated[:generated.index(end[0])], "token_ids"
        if not work.get("content"):
            ids = list(generated)
            while ids and ids[-1] in set(forcing.get("eos_ids") or []):
                ids.pop()
            return ids, "token_ids"
    if forcing.get("retokenize_available"):
        return tokenize_text(work["reasoning_text"]), "retokenize"
    return None, None


def forced_prefix(work, forcing, reasoning, how, budget):
    if how == "token_ids":
        return work["prompt_token_ids"] + reasoning[:budget] + forcing["close_ids"]
    if "chat_prompt_ids" not in work:
        work["chat_prompt_ids"] = tokenize_chat([{"role": "user", "content": work["prompt"]}], work["effort"])
    opening = [] if forcing.get("template_opens_think") else forcing["open_ids"]
    return work["chat_prompt_ids"] + opening + reasoning[:budget] + forcing["close_ids"]


def forced_answer(prefix, timeout, stop_ids):
    """Greedy answer after the forced '</think>': stops on the end-of-sequence ids (<|im_end|> 248046,
    <|endoftext|> 248044 for Qwen3.8, probed at start-up) or after ANSWER_TOKENS tokens."""
    reply = completion_request(prefix, ANSWER_TOKENS, timeout, stop=["<|im_end|>"], stop_token_ids=stop_ids)
    choice, usage = reply["choices"][0], reply.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return choice.get("text") or "", usage.get("completion_tokens"), choice.get("finish_reason"), cached


# ---------------- metrics (K6) and server health (K8) ----------------

METRIC_PATTERNS = {name: re.compile(rf"^vllm:{name}(?:_total)?(?:{{[^}}]*}})?\s+([\d.e+-]+)", re.M) for name in (
    "generation_tokens", "prompt_tokens", "num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
    "gpu_cache_usage_perc", "num_preemptions", "prefix_cache_queries", "prefix_cache_hits",
    "spec_decode_num_accepted_tokens", "spec_decode_num_draft_tokens")}
METRIC_KEYS = {"generation_tokens": "generation_tokens_total", "num_preemptions": "num_preemptions_total"}


def metrics_snapshot():
    with urllib.request.urlopen(f"{SERVER['url']}/metrics", timeout=5) as response:
        text = response.read().decode()
    row = {}
    for name, pattern in METRIC_PATTERNS.items():
        values = pattern.findall(text)
        if values:
            row[METRIC_KEYS.get(name, name)] = sum(float(value) for value in values)
    return row


def poll_metrics(stop_event):
    failures, stall = 0, {}
    while not stop_event.is_set():
        row = {"t": time.time() - START, "server": SERVER.get("config")}
        try:
            row.update(metrics_snapshot())
            failures = 0
            if stall_check(row, stall, time.time()):
                abort(f"stall: no token generated for {STALL_SECONDS:.0f} s while requests were running")
        except Exception as error:
            row["error"] = repr(error)[:120]
            failures += 1
            process = SERVER.get("process")
            if (process is not None and process.poll() is not None) or failures >= 8:
                if not SERVER_DEAD.is_set():
                    log("server is not answering: stop sending requests")
                SERVER_DEAD.set()
        with results_lock:
            results["metrics"].append(row)
        stop_event.wait(float(ENV("E2B_METRICS_SECONDS", "15")))


def cache_delta(before, after):
    return {"hit_tokens": after.get("prefix_cache_hits", 0) - before.get("prefix_cache_hits", 0),
            "query_tokens": after.get("prefix_cache_queries", 0) - before.get("prefix_cache_queries", 0)}


# ---------------- one test output ----------------

def retry_cap():
    """K13: tokens a tail retry may generate and still finish before new work stops."""
    return int(min(GENERATION_CAP, max(0.0, seconds_left() - 120) * RETRY_TOKENS_PER_SECOND))


def run_output(job, forcing, attempt=0, effort="xhigh", budgets=None, cap=None, phase=None, allow_retry=True):
    """One request for one test output, then forced answers; returns (record, follow-up retry attempts)."""
    stratum, task_id, test_index, task, answer = job
    budgets = BUDGETS if budgets is None else budgets
    prompt = build_prompt(task, test_index)
    record = {"stratum": stratum, "task": task_id, "test_index": test_index, "effort": effort, "attempt": attempt,
              "server_config": SERVER.get("config"), "t_start": time.time() - START, "forced": {}}
    if phase:
        record["phase"] = phase
    trace = {"task": task_id, "test_index": test_index, "effort": effort, "attempt": attempt, "phase": phase}
    retries = []
    try:
        max_tokens = cap or (GENERATION_CAP if attempt == 0 else retry_cap())
        if ABORT["reason"]:
            record.update({"infra": "aborted", "error": ABORT["reason"]})
            return record, retries
        if SERVER_DEAD.is_set():
            record.update({"infra": "server_dead", "error": "server not answering"})
            return record, retries
        if time.time() > stop_new_work() - 60 or max_tokens < RETRY_MIN_TOKENS:
            record["skipped"] = "deadline"
            return record, retries
        with_ids = forcing.get("mode") == "token_ids"
        if forcing.get("retokenize_available"):          # prompt + max_tokens must fit in --max-model-len
            prompt_length = len(tokenize_chat([{"role": "user", "content": prompt}], effort))
            max_tokens = min(max_tokens, MAX_MODEL_LEN - prompt_length - 64)
        reply = chat_request([{"role": "user", "content": prompt}], max_tokens,
                             max(30.0, seconds_left()), with_ids, effort=effort)
        choice = reply["choices"][0]
        message = choice.get("message", {})
        content = message.get("content") or ""
        reasoning_text = message.get("reasoning_content") or message.get("reasoning") or ""
        finish = choice.get("finish_reason")
        natural, natural_info = parse_answer(content, task, test_index) if finish == "stop" else (None, {})
        natural_raw = parse_grid(content) if finish == "stop" else None
        token_ids = choice.get("token_ids")
        think_end = forcing["think_end_ids"][0] if len(forcing.get("think_end_ids") or []) == 1 else None
        tail_grid = parse_answer(reasoning_text[-6000:], task, test_index)[0]
        record.update({"t_natural": time.time() - START, "finish_reason": finish, "max_tokens": max_tokens,
                       "prompt_tokens": reply.get("usage", {}).get("prompt_tokens"),
                       "completion_tokens": reply.get("usage", {}).get("completion_tokens"),
                       "natural_parsed": natural is not None, "natural_correct": natural == answer,
                       "natural_grid": natural, "natural_echo": natural_info,
                       "natural_raw_correct": natural_raw == answer, "answer_tail": content[-300:],
                       # K5 diagnostics: where did the answer go?
                       "content_chars": len(content), "reasoning_chars": len(reasoning_text),
                       "think_end_in_ids": (think_end in token_ids) if isinstance(token_ids, list) else None,
                       "last_ids": token_ids[-8:] if isinstance(token_ids, list) else None,
                       "reasoning_tail_grid": tail_grid, "reasoning_tail_correct": tail_grid == answer,
                       "reasoning_tail": reasoning_text[-600:],
                       "answer_location": ("content" if natural is not None else
                                           "reasoning_only" if tail_grid is not None else "none")})
        trace.update({"reasoning_text": reasoning_text, "content": content,
                      "prompt_token_ids": reply.get("prompt_token_ids"), "token_ids": token_ids})
        if forcing.get("mode") is None:
            return record, retries
        work = {"prompt": prompt, "effort": effort, "reasoning_text": reasoning_text, "content": content,
                "prompt_token_ids": reply.get("prompt_token_ids"), "token_ids": token_ids}
        reasoning, how = reasoning_ids(work, forcing)
        if reasoning is None:
            return record, retries
        record["reasoning_tokens"], record["forcing_mode"] = len(reasoning), how
        targets = [budget for budget in budgets if budget < len(reasoning)]
        if natural is None and len(reasoning) <= BUDGETS[-1]:
            targets.append(len(reasoning))          # no natural answer: force one from the whole reasoning
        for budget in targets:
            if time.time() > stop_new_work() or SERVER_DEAD.is_set():
                record["forced_skipped"] = "server_dead" if SERVER_DEAD.is_set() else "deadline"
                break
            prefix = forced_prefix(work, forcing, reasoning, how, budget)
            t0 = time.time()
            try:                                      # K3: one failed budget does not end the others
                text, tokens, forced_finish, cached = forced_answer(prefix, max(30.0, seconds_left()),
                                                                    forcing.get("eos_ids") or [])
            except Exception as error:
                record["forced"][str(budget)] = {"error": repr(error)[:200], "infra": infra_class(error)}
                continue
            grid, info = parse_answer(text, task, test_index)
            record["forced"][str(budget)] = {
                "parsed": grid is not None, "correct": grid == answer, "grid": grid, "echo": info,
                "raw_correct": parse_grid(text) == answer, "answer_tokens": tokens, "finish_reason": forced_finish,
                "seconds": round(time.time() - t0, 2), "prefix_tokens": len(prefix), "cached_tokens": cached,
                "think_end_count": prefix.count(think_end) if think_end is not None else None}
            check_forced(record["forced"][str(budget)], f"{task_id}_{test_index}@{budget}")
            trace.setdefault("forced_text", {})[str(budget)] = text[-3000:]
        full = record["forced"].get(str(len(reasoning)), {})
        usable = natural is not None or bool(full.get("parsed"))
        if (allow_retry and attempt == 0 and finish == "stop" and not usable
                and (record.get("completion_tokens") or 0) < RETRY_EARLY_TOKENS):
            record["retry_scheduled"] = True                     # K13: one fresh sample in the tail of the run
            retries.append(attempt + 1)
    except Exception as error:
        record.update({"error": repr(error)[:300], "infra": infra_class(error)})
    finally:
        record["t_end"] = time.time() - START
        append_trace(trace)
        with results_lock:
            results["requests"].append(record)
        log(f"{task_id}_{test_index} [{stratum} {effort} a{attempt}] finish={record.get('finish_reason')} "
            f"reasoning={record.get('reasoning_tokens')} natural={record.get('natural_correct')} "
            f"where={record.get('answer_location')} "
            f"forced={ {b: f.get('correct') for b, f in record['forced'].items()} } {record.get('error', '')}")
        save()
    return record, retries


def run_pool(items, workers, forcing):
    """K13 scheduler over (job, options) items: workers take first attempts first; a retry starts only when no
    first attempt is waiting, i.e. in the idle slots of the run's tail, and retry_cap() keeps it inside the
    deadline. Returns the records in completion order."""
    condition = threading.Condition()
    main = [(job, options, 0) for job, options in items]
    retries, running, done = [], [0], []

    def next_item():
        with condition:
            while True:
                if main:
                    running[0] += 1
                    return main.pop(0)
                if retries:
                    running[0] += 1
                    return retries.pop(0)
                if running[0] == 0:
                    return None
                condition.wait(5)

    def worker():
        while True:
            item = next_item()
            if item is None:
                return
            job, options, attempt = item
            follow = []
            try:
                record, follow = run_output(job, forcing, attempt=attempt, **options)
                done.append(record)
            finally:
                with condition:
                    running[0] -= 1
                    retries.extend((job, options, next_attempt) for next_attempt in follow)
                    condition.notify_all()

    threads = [threading.Thread(target=worker) for _ in range(max(1, min(workers, len(items))))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return done


# ---------------- summary ----------------

def answer_at(record, budget):
    """Correctness of this output's answer if thinking were limited to `budget` tokens; None if unknown."""
    reasoning = record.get("reasoning_tokens")
    if record.get("natural_parsed"):
        if reasoning is not None and reasoning <= budget:
            return record["natural_correct"]
        if reasoning is None and (record.get("completion_tokens") or 0) <= budget:   # no forcing available
            return record["natural_correct"]
    forced = record.get("forced", {})
    keys = [str(budget)] + ([str(reasoning)] if reasoning is not None and reasoning <= budget else [])
    for key in keys:
        entry = forced.get(key)
        if entry and "error" not in entry:
            return entry["correct"]
    return None


def throughput(rows):
    rates, rows = [], [r for r in rows if "generation_tokens_total" in r]
    for previous, current in zip(rows, rows[1:]):
        if (current.get("num_requests_running", 0) >= 8 and current["t"] > previous["t"]
                and current.get("server") == previous.get("server")):
            rates.append((current["generation_tokens_total"] - previous["generation_tokens_total"])
                         / (current["t"] - previous["t"]))
    rates.sort()
    overall = None
    if len(rows) >= 2 and rows[-1]["t"] > rows[0]["t"] and rows[-1].get("server") == rows[0].get("server"):
        overall = (rows[-1]["generation_tokens_total"] - rows[0]["generation_tokens_total"]) / (rows[-1]["t"] - rows[0]["t"])
    return {"median_tok_s_with_8plus_running": rates[len(rates) // 2] if rates else None,
            "samples": len(rates), "overall_tok_s": overall}


def failure_classes(records):
    """K7: infrastructure failures, outputs not run before the deadline, and finished outputs without any grid."""
    first = [r for r in records if r.get("attempt", 0) == 0]
    name = lambda r: f"{r['task']}_{r['test_index']}"                      # noqa: E731
    return {"infra": [name(r) for r in first if r.get("infra")],
            "not_run": [name(r) for r in first if r.get("skipped")],
            "no_grid": [name(r) for r in first if "finish_reason" in r and not r.get("infra") and not (
                r.get("natural_parsed") or any(f.get("parsed") for f in r.get("forced", {}).values()))],
            "forced_infra": [f"{name(r)}@{b}" for r in first for b, f in r.get("forced", {}).items() if f.get("infra")]}


def summarize(jobs, records):
    by_task = {}
    for record in records:
        if record.get("attempt", 0) == 0:
            by_task.setdefault((record["stratum"], record["task"]), []).append(record)
    expected_outputs = {}
    for stratum, task_id, *_ in jobs:
        expected_outputs[(stratum, task_id)] = expected_outputs.get((stratum, task_id), 0) + 1
    budgets = BUDGETS + ["natural"]
    per_stratum = {}
    for (stratum, task_id), count in expected_outputs.items():
        rows = by_task.get((stratum, task_id), [])
        entry = per_stratum.setdefault(stratum, {"tasks": 0, **{str(b): 0 for b in budgets}})
        entry["tasks"] += 1
        for budget in budgets:
            if budget == "natural":
                solved = len(rows) == count and all(r.get("natural_correct") for r in rows)
            else:
                solved = len(rows) == count and all(answer_at(r, budget) for r in rows)
            entry[str(budget)] += bool(solved)
    reasoning = sorted(r["reasoning_tokens"] for r in records if r.get("reasoning_tokens") is not None)
    classes = failure_classes(records)
    retried = [r for r in records if r.get("attempt", 0) == 1 and "finish_reason" in r]
    return {"outputs": len(jobs), "budgets": BUDGETS,
            "finished": sum(1 for r in records if "finish_reason" in r and r.get("attempt", 0) == 0),
            "tasks_solved_by_stratum_and_budget": per_stratum,
            "reasoning_tokens": {"n": len(reasoning), "median": reasoning[len(reasoning) // 2] if reasoning else None,
                                 "p90": reasoning[int(0.9 * (len(reasoning) - 1))] if reasoning else None,
                                 "hit_cap": sum(1 for r in records if r.get("finish_reason") == "length")},
            "answer_location": {where: sum(1 for r in records if r.get("answer_location") == where)
                                for where in ("content", "reasoning_only", "none")},
            "echo_rejections": sum(1 for r in records if (r.get("natural_echo") or {}).get("echoes_skipped")),
            "retries": {"scheduled": sum(1 for r in records if r.get("retry_scheduled")), "run": len(retried),
                        "with_grid": sum(1 for r in retried if r.get("natural_parsed")
                                         or any(f.get("parsed") for f in r.get("forced", {}).values()))},
            "failure_classes": classes,
            "failures": sorted(set(classes["infra"] + classes["not_run"] + classes["no_grid"])),
            "throughput": throughput(results["metrics"])}


def build_jobs(challenges, solutions, design=None, skip=()):
    jobs = []
    design = design or DESIGN
    for stratum in STRATUM_ORDER:
        for task_id in design.get(stratum, []):
            for test_index in range(len(challenges[task_id]["test"])):
                if f"{task_id}_{test_index}" in skip:
                    continue
                jobs.append((stratum, task_id, test_index, challenges[task_id], solutions[task_id][test_index]))
    return jobs


# ---------------- Wave 1: stress test, prefix-cache probe, teacher-forced scoring (K10, K11) ----------------

def synthetic_prompts(challenges, count, length):
    """`count` distinct token sequences of `length` tokens built from evaluation prompts (each starts elsewhere)."""
    pieces = [tokenize_text(build_prompt(task, 0)) for task in list(challenges.values())[:40]]
    prompts = []
    for start in range(count):
        ids, k = [], start
        while len(ids) < length:
            ids += pieces[k % len(pieces)]
            k += 1
        prompts.append(ids[:length])
    return prompts


def concurrent(calls):
    """Run zero-argument callables in parallel; returns (results or None, errors)."""
    outcomes, errors = [None] * len(calls), []

    def one(index):
        try:
            outcomes[index] = calls[index]()
        except Exception as error:
            errors.append(repr(error)[:160])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(calls))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outcomes, errors


def stress_test(prompts, decode_tokens):
    """All prompts at once, `decode_tokens` greedy tokens each (ignore_eos): KV use, preemptions, errors."""
    peaks, stop = {"kv": 0.0, "running": 0.0}, threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                row = metrics_snapshot()
                peaks["kv"] = max(peaks["kv"], row.get("kv_cache_usage_perc", row.get("gpu_cache_usage_perc", 0.0)))
                peaks["running"] = max(peaks["running"], row.get("num_requests_running", 0.0))
            except Exception:
                pass
            stop.wait(2)

    before = metrics_snapshot()
    watcher = threading.Thread(target=sampler, daemon=True)
    watcher.start()
    t0 = time.time()
    _, errors = concurrent([lambda ids=ids: completion_request(ids, decode_tokens, max(60.0, seconds_left()),
                                                                ignore_eos=True) for ids in prompts])
    stop.set()
    after = metrics_snapshot()
    return {"requests": len(prompts), "context": len(prompts[0]) if prompts else 0, "errors": errors,
            "wall_seconds": round(time.time() - t0, 1),
            "generated_tokens": after.get("generation_tokens_total", 0) - before.get("generation_tokens_total", 0),
            "peak_kv_usage": peaks["kv"], "peak_running": peaks["running"],
            "preemptions": after.get("num_preemptions_total", 0) - before.get("num_preemptions_total", 0),
            "server_alive": not SERVER_DEAD.is_set() and server_is_ready()}


def decode_speed(prompts, decode_tokens):
    """Per-request decode speed at long context: the stress prompts again (now cached, so almost no prefill)."""
    t0 = time.time()
    _, errors = concurrent([lambda ids=ids: completion_request(ids, decode_tokens, max(60.0, seconds_left()),
                                                                ignore_eos=True) for ids in prompts])
    wall = time.time() - t0
    return {"requests": len(prompts), "decode_tokens": decode_tokens, "wall_seconds": round(wall, 1),
            "tok_s_per_request": round(decode_tokens / wall, 2) if wall else None,
            "aggregate_tok_s": round(len(prompts) * decode_tokens / wall, 1) if wall else None, "errors": errors}


def prefix_probe(sequence, block_size, lengths=(8192 + 37, 16384 + 37, 24576 + 37, 32768 + 37), compare=64):
    """Prefix-cache reuse on one cached sequence (one request at a time) and a warm-versus-cold equality check."""
    out = {"block_size": block_size, "prefixes": []}
    completion_request(sequence, 1, 300)                          # make sure the whole sequence is cached
    for length in lengths:
        if length >= len(sequence):
            break
        before = metrics_snapshot()
        t0 = time.time()
        reply = completion_request(sequence[:length], 1, 300)
        delta = cache_delta(before, metrics_snapshot())
        cached = ((reply.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        cacheable = (length - 1) // block_size * block_size
        out["prefixes"].append({"length": length, "seconds": round(time.time() - t0, 2), **delta,
                                "cached_tokens": cached, "cacheable": cacheable,
                                "hit_share": round(max(cached, delta["hit_tokens"]) / cacheable, 3) if cacheable
                                else None})
    length = min(len(sequence) - 1, lengths[-1])
    warm = completion_request(sequence[:length], compare, 300, return_token_ids=True)["choices"][0]
    cold = completion_request(sequence[:length], compare, 300, return_token_ids=True,
                              cache_salt=uuid.uuid4().hex)["choices"][0]
    a, b = warm.get("token_ids") or [], cold.get("token_ids") or []
    out["warm_cold_identical_leading_tokens"] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                                                     min(len(a), len(b)))
    out["warm_cold_compared"] = min(len(a), len(b))
    return out


def next_token_logprobs(prefix, timeout=120.0):
    """Top-k next-token log-probabilities after `prefix` (the raw target distribution) as [(token id, logprob)],
    most likely first. A greedy one-token request: logits for one position only, so it cannot run out of memory the
    way prompt_logprobs can (that computes full-vocabulary logits for every token of a 2,048-token prefill chunk)."""
    reply = completion_request(prefix, 1, timeout, logprobs=PROBE_TOPK, return_tokens_as_token_ids=True)
    top = ((reply["choices"][0].get("logprobs") or {}).get("top_logprobs") or [None])[0] or {}
    pairs = sorted(((lp, int(token.split(":", 1)[1])) for token, lp in top.items() if token.startswith("token_id:")),
                   reverse=True)
    return [(token, lp) for lp, token in pairs[:PROBE_TOPK]]


def probe_positions(prompt_length, total_length, block):
    """Generated positions just after cache-block boundaries (a probe recomputes at most PROBES_PER_BLOCK tokens on top
    of the cached prefix), thinned to PROBE_LIMIT, plus the last position (the sampled end of the reply)."""
    positions, boundary = [], (prompt_length // block + 1) * block
    while boundary < total_length - 1:
        positions += [p for p in range(boundary + 1, boundary + 1 + PROBES_PER_BLOCK) if p < total_length - 1]
        boundary += block
    if len(positions) > PROBE_LIMIT - 1:
        step = len(positions) / (PROBE_LIMIT - 1)
        positions = [positions[int(i * step)] for i in range(PROBE_LIMIT - 1)]
    return positions + [total_length - 1]


def score_positions(ids, positions):
    """Cache the whole sequence with one prefill, then the next-token distribution at each position (in parallel)."""
    completion_request(ids, 1, max(120.0, seconds_left()))
    tops = {}

    def probe(chunk):
        for position in chunk:
            tops[position] = next_token_logprobs(ids[:position])

    chunks = [positions[i::PROBE_THREADS] for i in range(PROBE_THREADS)]
    _, errors = concurrent([lambda chunk=chunk: probe(chunk) for chunk in chunks if chunk])
    return {"positions": positions, "actual": [ids[p] for p in positions], "top": [tops.get(p) for p in positions],
            "errors": errors}


def calibration(scored, top_k=20, top_p=0.95):
    """MTP check: are the sampled tokens distributed like the target's top-k / top-p distribution? Returns the z score
    of sum(log q(x) + H(q)) (about 0 for a correct sampler) and the share of sampled tokens outside the nucleus.
    Exact with top-k 20 sampling: a sampled token is always among the target's top 20."""
    total = variance = 0.0
    outside = counted = 0
    for top, token in zip(scored["top"], scored["actual"]):
        if not top:
            continue
        pairs = top[:top_k]
        weights = [math.exp(lp - pairs[0][1]) for _, lp in pairs]
        probs = [w / sum(weights) for w in weights]
        keep, cumulative = 0, 0.0
        while keep < len(probs) and cumulative < top_p:
            cumulative += probs[keep]
            keep += 1
        mass = sum(probs[:keep])
        q = {pairs[i][0]: probs[i] / mass for i in range(keep)}
        counted += 1
        if token not in q:
            outside += 1
            continue
        entropy = -sum(v * math.log(v) for v in q.values())
        total += math.log(q[token]) + entropy
        variance += sum(v * math.log(v) ** 2 for v in q.values()) - entropy ** 2
    return {"positions": counted, "z": round(total / math.sqrt(variance), 2) if variance > 0 else None,
            "out_of_support": round(outside / counted, 5) if counted else None}


def compare_scores(a, b):
    """Next-token distributions of two server configs (or one config twice) at the same positions."""
    compared = disagree = 0
    deltas, variation = [], []
    for top_a, top_b in zip(a["top"], b["top"]):
        if not top_a or not top_b:
            continue
        compared += 1
        if top_a[0][0] != top_b[0][0]:
            disagree += 1
        else:
            deltas.append(abs(top_a[0][1] - top_b[0][1]))
        pa, pb = ({t: math.exp(lp) for t, lp in top} for top in (top_a, top_b))
        variation.append(0.5 * sum(abs(pa.get(t, 0.0) - pb.get(t, 0.0)) for t in set(pa) | set(pb)))
    return {"positions": compared, "top1_disagreement": round(disagree / compared, 5) if compared else None,
            "mean_abs_delta_top1_logprob": round(sum(deltas) / len(deltas), 5) if deltas else None,
            "mean_total_variation": round(sum(variation) / len(variation), 5) if variation else None}


def stop_position(scored, think_end_id):
    """At the last position (the sampled end of the reply): log p of that token and of '</think>' (None = not in the
    top 20; logp_floor is then an upper bound)."""
    top = scored["top"][-1] or []
    lookup = dict(top)
    return {"logp_eos": lookup.get(scored["actual"][-1]), "logp_think_end": lookup.get(think_end_id),
            "logp_floor": top[-1][1] if top else None}


def load_traces():
    traces = {}
    path = os.path.join(OUT_DIR, "e2b_traces.jsonl")
    if os.path.exists(path):
        for line in open(path):
            trace = json.loads(line)
            traces[(trace["task"], trace["test_index"], trace.get("effort", "xhigh"), trace.get("attempt", 0),
                    trace.get("phase"))] = trace
    return traces


def scoring_set(records, traces, forcing):
    """Traces for the MTP check, most informative first: low-effort replies that stopped with empty content, xhigh
    replies that stopped with empty content, the longest xhigh natural answer (also probed where '</think>' was
    emitted), then the longest xhigh traces; at most SCORED_TRACES."""
    eos = sorted(set(forcing.get("eos_ids") or []))
    think_end = (forcing.get("think_end_ids") or [None])[0]

    def empty_stop(record):
        return record.get("finish_reason") == "stop" and not record.get("content_chars")

    low = [r for r in records if r.get("effort") == "low" and empty_stop(r)]
    high = sorted((r for r in records if r.get("effort") == "xhigh" and r.get("attempt", 0) == 0
                   and r.get("finish_reason")), key=lambda r: -(r.get("completion_tokens") or 0))
    ordered = low + [r for r in high if empty_stop(r)] + [r for r in high if r.get("natural_parsed")][:1] + high
    chosen, seen = [], set()
    for record in ordered:
        key = f"{record['task']}_{record['test_index']}_{record['effort']}"
        if key in seen or len(chosen) >= SCORED_TRACES:
            continue
        seen.add(key)
        trace = traces.get((record["task"], record["test_index"], record["effort"], record.get("attempt", 0),
                            record.get("phase")))
        if not trace or not trace.get("prompt_token_ids") or not isinstance(trace.get("token_ids"), list):
            continue
        generated = list(trace["token_ids"])
        stopped = empty_stop(record)
        if stopped and eos and (not generated or generated[-1] not in eos):
            generated.append(eos[0])                 # score the end-of-sequence the server did not return
        item = {"key": key, "prompt": trace["prompt_token_ids"], "generated": generated, "stopped_empty": stopped}
        if think_end is not None and think_end in generated:
            item["think_end_position"] = len(trace["prompt_token_ids"]) + generated.index(think_end)
        chosen.append(item)
    return chosen


def score_all(chosen, block):
    """Probe every chosen trace; the probed positions are fixed on first use so both servers see the same ones."""
    scored = {}
    for item in chosen:
        if seconds_left() < GATES["scoring"] * 60:
            break
        ids = item["prompt"] + item["generated"]
        positions = item.setdefault("positions", sorted(set(
            probe_positions(len(item["prompt"]), len(ids), block)
            + ([item["think_end_position"]] if "think_end_position" in item else []))))
        try:
            scored[item["key"]] = score_positions(ids, positions)
        except Exception as error:
            results["canary"].setdefault("scoring_errors", []).append(f"{item['key']}: {error!r}"[:200])
    return scored


def noise_floor(chosen, scored_b):
    """BF16 against itself: the shortest trace probed again while another trace is probed alongside."""
    items = sorted((c for c in chosen if c["key"] in scored_b), key=lambda c: len(c["generated"]))
    if not items:
        return {}
    target = items[0]
    calls = [lambda: score_positions(target["prompt"] + target["generated"], target["positions"])]
    if len(items) > 1:
        other = items[1]
        calls.append(lambda: score_positions(other["prompt"] + other["generated"], other["positions"]))
    outcomes, errors = concurrent(calls)
    if outcomes[0] is None:
        return {"errors": errors}
    return {"key": target["key"], **compare_scores(scored_b[target["key"]], outcomes[0])}


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else None


def verdict(canary, forcing):
    """Pre-registered Wave-1 decisions; thresholds at the top of the file."""
    out = {}
    a, b = canary.get("phase_a", {}), canary.get("phase_b", {})
    records = canary.get("records", [])
    out["startup"] = "PASS" if a.get("config") == "fp8_mtp" else ("RE-PROJECT" if a.get("config") else "FAIL")
    capabilities = a.get("capabilities", {})
    out["probes"] = ("PASS" if forcing.get("mode") == "token_ids" and capabilities.get("logprobs_token_ids") is True
                     and forcing.get("eos_ids") else "FIX")
    stress = a.get("stress") or canary.get("batch") or {}
    out["kv_stress"] = (None if not stress else "PASS" if (not stress["errors"] and stress["server_alive"]
                                                          and not stress["preemptions"]
                                                          and stress["peak_kv_usage"] <= 0.98)
                        else "REDUCE-CONCURRENCY" if stress["server_alive"] else "FAIL")
    speed = (a.get("decode") or canary.get("batch") or {}).get("tok_s_per_request")
    out["speed"] = (None if speed is None else "PASS" if speed >= SPEED_FULL else
                    "PASS-PARTIAL" if speed >= SPEED_PARTIAL else "FAIL")
    block = int(a.get("block_size") or 16)
    hits = [f["cached_tokens"] / max(1, (f["prefix_tokens"] - 1) // block * block)
            for r in records for f in r.get("forced", {}).values()
            if f.get("cached_tokens") is not None and "error" not in f and r.get("effort") == "xhigh"]
    probe = a.get("prefix") or {}
    identical = probe.get("warm_cold_identical_leading_tokens")
    out["prefix_cache"] = ("FAIL" if identical is not None and identical < min(16, probe.get("warm_cold_compared", 16))
                           else "PASS" if hits and median(hits) >= PREFIX_HIT_MIN else "SLOW" if hits else None)
    xhigh = [r for r in records if r.get("effort") == "xhigh" and r.get("attempt", 0) == 0]
    forced = [f for r in xhigh for budget, f in r.get("forced", {}).items()
              if "error" not in f and int(budget) >= 16384]
    leaks = [r["task"] for r in xhigh for f in r.get("forced", {}).values()
             if f.get("think_end_count") not in (None, 1)]
    out["real_outputs"] = (
        "FAIL" if any(r.get("infra") for r in xhigh) or leaks else
        "FIX-THEN-GO" if any(r.get("answer_location") == "reasoning_only" and r.get("finish_reason") == "stop"
                             for r in xhigh) else
        "PASS" if not forced or (sum(bool(f.get("parsed")) for f in forced) >= 2 * len(forced) / 3
                                 and sum(f.get("finish_reason") == "stop" for f in forced) >= 0.9 * len(forced))
        else "FIX")
    out["answers_cut_at_cap"] = sum(f.get("finish_reason") == "length" for r in xhigh for f in r.get("forced", {}).values())
    comparison = canary.get("comparison", {})
    floor = (comparison.get("floor") or {}).get("top1_disagreement")
    fp8 = [c["top1_disagreement"] for key, c in comparison.items()
           if key != "floor" and c.get("top1_disagreement") is not None]
    stops = canary.get("stop_positions", {})
    paired = {k: s for k, s in stops.items() if s.get("a") and s.get("b")}

    def prefers_stop(side):          # end-of-sequence more likely than '</think>' (absent from the top 20 = less likely)
        eos, think = side["logp_eos"], side["logp_think_end"]
        return eos is not None and (think is None or eos > think)

    flips = [k for k, s in paired.items() if prefers_stop(s["a"]) and not prefers_stop(s["b"])
             and s["b"]["logp_think_end"] is not None]
    fp8_bad = bool(fp8) and median(fp8) > max(FP8_TOP1_DISAGREE_MAX, 3 * (floor or 0.0))
    out["fp8_kv_implicated"] = None if not fp8 else bool(fp8_bad or (len(paired) >= 3 and len(flips) >= len(paired) / 2))
    calib = canary.get("calibration", {})
    zs = [abs(c["z"]) for c in calib.values() if c.get("z") is not None]
    outside = [c["out_of_support"] for c in calib.values() if c.get("out_of_support") is not None]
    with_a = {k: s for k, s in stops.items() if s.get("a")}
    rare = [k for k, s in with_a.items()
            if s["a"]["logp_eos"] is None or math.exp(s["a"]["logp_eos"]) < STOP_EOS_MIN_PROB]
    out["mtp_implicated"] = (None if not zs else bool(max(zs) > MTP_Z_MAX or max(outside) > MTP_OUT_OF_SUPPORT_MAX
                                                       or (len(with_a) >= 3 and len(rare) >= len(with_a) / 2)))
    out["recommended_server_config"] = ("bf16_mtp" if out["fp8_kv_implicated"] and not out["mtp_implicated"] else
                                        "bf16" if out["fp8_kv_implicated"] else
                                        "fp8" if out["mtp_implicated"] else "fp8_mtp")
    out["wave2_concurrency"] = 16 if out["kv_stress"] == "REDUCE-CONCURRENCY" else CONCURRENCY
    out["wave2_plan"] = (None if out["speed"] is None else "33 outputs in one session" if out["speed"] != "FAIL"
                         else "re-plan: per-request speed too low")
    if b.get("capacity"):
        out["bf16_capacity"] = b["capacity"]
    return out


def switch_server(model_dir, name, phase):
    """Canary phase B: restart vLLM with another config (tests: switch to the second mock server)."""
    if EXTERNAL_SERVER:
        if not EXTERNAL_SERVER_B:
            return None
        SERVER.update({"url": EXTERNAL_SERVER_B, "config": name, "capacity": {}})
        return name
    stop_server()
    return start_with_ladder(model_dir, name, phase, reserve_minutes=20)


def bf16_stress_count(capacity, available):
    concurrency = capacity.get("max_concurrency")
    if not concurrency:
        return max(1, available // 2)
    return max(1, min(available, int(0.85 * concurrency * MAX_MODEL_LEN / (STRESS_CONTEXT + STRESS_DECODE))))


def low_jobs(challenges, solutions):
    jobs = []
    for key in E1_EMPTY_LOW:
        task_id, index = key.rsplit("_", 1)
        jobs.append(("e1_empty_low", task_id, int(index), challenges[task_id], solutions[task_id][int(index)]))
    return jobs


LOW_OPTIONS = {"effort": "low", "budgets": [], "cap": LOW_GENERATION_CAP, "allow_retry": False}


def batch_facts(records, rows):
    """Wave 1 without a synthetic stress test: KV use, preemptions and decode speed of the real batch itself."""
    rows = [r for r in rows if "error" not in r]
    first = next((r for r in rows if "num_preemptions_total" in r), {})
    last = next((r for r in reversed(rows) if "num_preemptions_total" in r), {})
    speeds = sorted(r["completion_tokens"] / (r["t_natural"] - r["t_start"]) for r in records
                    if r.get("completion_tokens") and r.get("t_natural", 0) > r.get("t_start", 0))
    return {"errors": [r["error"] for r in records if r.get("infra")],
            "server_alive": not SERVER_DEAD.is_set() and server_is_ready(),
            "peak_kv_usage": max((r.get("kv_cache_usage_perc", r.get("gpu_cache_usage_perc", 0.0)) for r in rows),
                                 default=0.0),
            "peak_running": max((r.get("num_requests_running", 0.0) for r in rows), default=0.0),
            "preemptions": last.get("num_preemptions_total", 0) - first.get("num_preemptions_total", 0),
            "tok_s_per_request": round(speeds[len(speeds) // 2], 2) if speeds else None,
            "requests": len(records)}


def run_canary(challenges, solutions, model_dir, forcing):
    canary = results["canary"]
    a = canary["phase_a"] = {"config": SERVER.get("config"), "capacity": SERVER.get("capacity", {}),
                             "extras": CANARY_EXTRAS}
    a["block_size"] = int(a["capacity"].get("block_size") or 16)
    a["capabilities"] = probe_capabilities()                     # C1: endpoint probes
    log(f"capabilities: {a['capabilities']}")
    try:                                                         # C1: prefix-cache micro-probe (~1 min)
        sequence = synthetic_prompts(challenges, 1, 8 * a["block_size"] + 64)[0]
        a["prefix"] = prefix_probe(sequence, a["block_size"], lengths=(4 * a["block_size"] + 37,
                                                                       7 * a["block_size"] + 37), compare=32)
    except Exception as error:
        a["prefix"] = {"error": repr(error)[:200]}
    log(f"prefix micro-probe: {a['prefix']}")
    prompts = []
    if CANARY_EXTRAS["stress"] and seconds_left() > GATES["stress"] * 60:
        prompts = synthetic_prompts(challenges, min(CONCURRENCY, 20), STRESS_CONTEXT)
        a["stress"] = stress_test(prompts, STRESS_DECODE)
        log(f"stress: {a['stress']}")
        a["decode"] = decode_speed(prompts, 256)
        log(f"decode at {STRESS_CONTEXT} tokens: {a['decode']}")
    xhigh = [(job, {"phase": "A"}) for job in build_jobs(challenges, solutions, design={"qwen_only": CANARY_TASKS})]
    low = ([(job, dict(LOW_OPTIONS, phase="A")) for job in low_jobs(challenges, solutions)]
           if CANARY_EXTRAS["low_rerun"] else [])
    t_batch = time.time() - START
    records = run_pool(xhigh + low, len(xhigh) + len(low), forcing)    # one batch: every output starts at once
    canary["records"] = records
    canary["batch"] = batch_facts([r for r in records if r.get("effort") == "xhigh"],
                                  [r for r in results["metrics"] if r["t"] >= t_batch])
    log(f"batch: {canary['batch']}")
    canary["low_empty_phase_a"] = sorted(f"{r['task']}_{r['test_index']}" for r in records
                                         if r.get("effort") == "low" and r.get("finish_reason") == "stop"
                                         and not r.get("content_chars"))
    chosen = scoring_set(records, load_traces(), forcing) if (CANARY_EXTRAS["mtp_check"]
                                                             or CANARY_EXTRAS["phase_b"]) else []
    canary["scored"] = [c["key"] for c in chosen]
    scored_a = score_all(chosen, a["block_size"])
    think_end = (forcing.get("think_end_ids") or [None])[0]
    canary["calibration"] = {c["key"]: calibration(scored_a[c["key"]]) for c in chosen
                             if c["key"] in scored_a}
    stops = {c["key"]: {"a": stop_position(scored_a[c["key"]], think_end)} for c in chosen
             if c["stopped_empty"] and c["key"] in scored_a}
    emission = {}                     # the target's own probability of '</think>' where the sampler emitted it
    for c in chosen:
        if "think_end_position" in c and c["key"] in scored_a:
            scored = scored_a[c["key"]]
            top = scored["top"][scored["positions"].index(c["think_end_position"])] or []
            tokens = [token for token, _ in top]
            emission[c["key"]] = {"logp_think_end": dict(top).get(think_end),
                                  "rank": tokens.index(think_end) + 1 if think_end in tokens else None,
                                  "top1": tokens[0] if tokens else None}
    canary["think_end_emission"] = emission
    log(f"phase A scored {len(scored_a)} traces; calibration {canary['calibration']}")
    if (CANARY_EXTRAS["phase_b"] and seconds_left() > GATES["phase_b"] * 60
            and switch_server(model_dir, "bf16_mtp", "B")):
        b = canary["phase_b"] = {"config": SERVER.get("config"), "capacity": SERVER.get("capacity", {})}
        forcing_b = probe_forcing()
        scored_b = score_all(chosen, a["block_size"])
        canary["comparison"] = {key: compare_scores(scored_a[key], scored_b[key]) for key in scored_a
                                if key in scored_b}
        canary["comparison"]["floor"] = noise_floor(chosen, scored_b)
        for key in stops:
            if key in scored_b:
                stops[key]["b"] = stop_position(scored_b[key], think_end)
        log(f"FP8 vs BF16: {canary['comparison']}")
        if prompts and seconds_left() > GATES["bf16_stress"] * 60:
            count = bf16_stress_count(b["capacity"], len(prompts))
            b["stress"] = stress_test(prompts[:count], STRESS_DECODE)
            b["decode"] = decode_speed(prompts[:count], 256)
            log(f"BF16 stress {b['stress']} decode {b['decode']}")
        empty = [(job, dict(LOW_OPTIONS, phase="B")) for job in low_jobs(challenges, solutions)
                 if f"{job[1]}_{job[2]}" in canary["low_empty_phase_a"]]
        if empty and seconds_left() > GATES["resample"] * 60:
            rerun = run_pool(empty, len(empty), forcing_b)
            canary["low_empty_phase_b"] = sorted(f"{r['task']}_{r['test_index']}" for r in rerun
                                                 if r.get("finish_reason") == "stop" and not r.get("content_chars"))
            canary["low_rerun_count_phase_b"] = len(rerun)
    canary["stop_positions"] = stops
    canary["verdict"] = verdict(canary, forcing)
    canary["verdict"]["abort"] = results.get("abort")
    log(f"canary verdict: {canary['verdict']}")
    return [job for job, _ in xhigh], [r for r in records if r.get("effort") == "xhigh"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results["config"] = {"mode": MODE, "generation_cap": GENERATION_CAP, "budgets": BUDGETS,
                         "answer_tokens": ANSWER_TOKENS, "concurrency": CONCURRENCY, "max_model_len": MAX_MODEL_LEN,
                         "sampling": SAMPLING, "design": DESIGN, "site_dir": SITE_DIR, "server_config": SERVER_CONFIG,
                         "skip_outputs": sorted(SKIP_OUTPUTS), "deadline_minutes": (GLOBAL_DEADLINE - START) / 60}
    results["machine"] = machine_facts()
    log(f"python {sys.version.split()[0]}; mode {MODE}; machine: {results['machine']['nproc']} cpus")
    data_file = ENV("E2B_DATA_FILE") or find_one("/kaggle/input/**/arc-agi_evaluation_challenges.json")
    challenges = json.load(open(data_file))
    solutions = json.load(open(data_file.replace("challenges", "solutions")))
    first_config = "fp8_mtp" if MODE == "canary" else SERVER_CONFIG
    model_dir = None
    if EXTERNAL_SERVER:
        SERVER["config"] = first_config
    else:
        model_dir = os.path.dirname(find_one("/kaggle/input/**/qwen3-8-27b-fp8-official/**/config.json"))
        wheelhouse = os.path.dirname(find_one("/kaggle/input/**/arc3-vllm-h100-wheelhouse-v3/**/requirements.lock"))
        verification = {}

        def verify_in_background():
            t0 = time.time()
            checked, bad = verify_weights(model_dir)
            verification.update({"checked": checked, "bad": bad, "seconds": time.time() - t0})

        verifier = threading.Thread(target=verify_in_background, daemon=True)
        verifier.start()
        t0 = time.time()
        install_vllm(wheelhouse, verified_extra_wheels())
        results["install_seconds"] = time.time() - t0
        verifier.join(timeout=INSTALL_SECONDS)
        results["weights_verification"] = verification
        log(f"vLLM installed in {results['install_seconds']:.0f}s ({results['env_versions']}); "
            f"weights: {verification.get('checked')} files, problems {verification.get('bad')}")
        if verification.get("bad") or not verification:
            results["errors"].append("weight verification failed or did not finish - aborting")
            return
        if start_with_ladder(model_dir, first_config, "A" if MODE == "canary" else "main",
                             reserve_minutes=60 if MODE == "canary" else 40) is None:
            results["errors"].append("no server option set started")
            return

    forcing = probe_forcing()
    results["forcing"] = {k: v for k, v in forcing.items() if k != "open_ids"}
    if model_dir:
        eos = json.load(open(os.path.join(model_dir, "generation_config.json"))).get("eos_token_id")
        results["forcing"]["eos_ids_match_generation_config"] = sorted(forcing.get("eos_ids") or []) == sorted(
            eos if isinstance(eos, list) else [eos])
    log(f"forced-answer mode: {forcing.get('mode')} {forcing.get('error', '')}")
    stop_event = threading.Event()
    poller = threading.Thread(target=poll_metrics, args=(stop_event,), daemon=True)
    poller.start()
    results["generation_started"] = time.time() - START
    if MODE == "canary":
        jobs, records = run_canary(challenges, solutions, model_dir, forcing)
    else:
        jobs = build_jobs(challenges, solutions, skip=SKIP_OUTPUTS)
        log(f"{len(jobs)} outputs from {sum(len(v) for v in DESIGN.values())} tasks")
        records = run_pool([(job, {}) for job in jobs], CONCURRENCY, forcing)
    stop_event.set()
    results["generation_ended"] = time.time() - START
    results["summary"] = summarize(jobs, records)
    log(f"summary: {json.dumps(results['summary'])[:1500]}")
    if not EXTERNAL_SERVER:
        capacity = []
        for server_log in glob.glob(os.path.join(OUT_DIR, "vllm_server_*.log")):
            for line in open(server_log, errors="replace"):
                if re.search(r"Maximum concurrency|KV cache|GPU blocks|Model loading took|preempt|block size", line):
                    capacity.append(line.strip()[-220:])
        results["server_capacity_log"] = capacity[-40:]


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        results["errors"].append(repr(error))
        log(f"FATAL {error!r}")
    finally:
        save()
        if not EXTERNAL_SERVER:
            subprocess.run(["pkill", "-f", "vllm.entrypoints"], check=False)
            shutil.rmtree(SITE_DIR, ignore_errors=True)
