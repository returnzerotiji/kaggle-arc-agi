"""E1 - smallest useful experiment for Qwen3.8-27B on Kaggle 4xL4 (offline, commit run only).

Measures, under a hard time cap:
  1. that the attached weights are byte-identical to the official Qwen/Qwen3.8-27B-FP8 release,
  2. vLLM install + model load time on 4xL4,
  3. aggregate generation throughput (tokens/s) with 16 concurrent long reasoning requests,
  4. completion tokens per request at reasoning_effort=low and =xhigh,
  5. whether our offline setup reproduces ARC Prize's per-task results on pre-registered eval tasks.
Writes /kaggle/working/e1_results.json. Never submits anything.
"""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

START = time.time()
GLOBAL_DEADLINE = START + 95 * 60     # whole experiment ends by then, whatever happens
GENERATION_SECONDS = 40 * 60          # hard cap for the measurement phase
SERVER_START_SECONDS = 20 * 60        # per server option set
PORT = 8000
MAX_TOKENS = 49152
OUT_PATH = "/kaggle/working/e1_results.json"

# Pre-registered on 2026-10-16 (reference/e1_task_selection.json) from ARC Prize's per-task table.
LOW_TASKS = ["136b0064", "1ae2feb7", "291dc1e1", "31f7f899", "4a21e3da", "58490d8a",
             "65b59efc", "8f215267", "13e47133", "446ef5d2", "800d221b", "b6f77b65"]
ARC_PRIZE_LOW_SOLVED = {"136b0064", "1ae2feb7", "291dc1e1", "31f7f899", "4a21e3da",
                        "58490d8a", "65b59efc", "8f215267"}
XHIGH_TASKS = ["0934a4d8", "3dc255db", "7b3084d4", "cb2d8a2c"]   # all solved by ARC Prize at xhigh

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

results = {"started": START, "events": [], "requests": [], "metrics": [], "errors": []}


def log(message):
    line = f"[{time.time() - START:7.1f}s] {message}"
    print(line, flush=True)
    results["events"].append(line)


def save():
    with open(OUT_PATH, "w") as handle:
        json.dump(results, handle, indent=1)


def find_one(pattern):
    matches = sorted(glob.glob(pattern, recursive=True))
    if not matches:
        raise FileNotFoundError(pattern)
    return matches[0]


# ---------------- weight verification ----------------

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
    jobs = []
    for relative_path, (expected_hash, is_lfs) in REFERENCE_HASHES.items():
        jobs.append((relative_path, expected_hash, is_lfs, model_dir))
    with Pool(16) as pool:
        outcomes = pool.map(check_one_file, jobs)
    bad = [(path, status) for path, status in outcomes if status != "ok"]
    return len(jobs), bad


# ---------------- vLLM environment and server ----------------

# Only these two PyPI wheels are taken from the keithtyser/taaf-duck-qwen38-serving-v1 dataset, and only if their
# SHA-256 equals PyPI's published digest (checked 2026-10-16). Nothing else in that dataset is read.
VERIFIED_EXTRA_WHEELS = {
    "transformers-5.8.0-py3-none-any.whl": "e9d2cae6d195a7e1e05164c5ebf26142a7044e4dc4267274f4809204f92827e4",
    "huggingface_hub-1.5.0-py3-none-any.whl": "c9c0b3ab95a777fc91666111f3b3ede71c0cdced3614c553a64e98920585c4ee",
}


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


SITE_DIR = "/kaggle/working/vllm-site-packages"    # deleted at the end so it is not saved as output


def server_environment():
    env = dict(os.environ)
    env.update({"PYTHONPATH": SITE_DIR, "USE_TF": "0", "TRANSFORMERS_NO_TF": "1",
                "TRANSFORMERS_NO_TORCHVISION": "1", "VLLM_NO_USAGE_STATS": "1",
                "LIBRARY_PATH": "/usr/local/nvidia/lib64:" + os.environ.get("LIBRARY_PATH", "")})
    return env


def install_vllm(wheelhouse_dir, extra_wheels):
    """Install the pinned wheelhouse into a separate --target dir (recipe proven on Kaggle 4xL4 by the
    public 27B notebook). The notebook's own packages are untouched; the server uses PYTHONPATH."""
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", wheelhouse_dir,
                    "--requirement", os.path.join(wheelhouse_dir, "requirements.lock"), "--target", SITE_DIR,
                    "--upgrade", "--ignore-installed", "--only-binary", ":all:", "--no-compile",
                    "--disable-pip-version-check", "--no-warn-conflicts", "-q"], check=True)
    if extra_wheels:
        for pattern in ("transformers", "transformers-*.dist-info", "huggingface_hub", "huggingface_hub-*.dist-info"):
            for path in glob.glob(os.path.join(SITE_DIR, pattern)):
                shutil.rmtree(path, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", SITE_DIR,
                        "--upgrade", "--force-reinstall", "--no-compile", "--disable-pip-version-check", "-q",
                        *extra_wheels], check=True)
    versions = subprocess.run([sys.executable, "-c",
                               "import vllm, torch, transformers; "
                               "print(vllm.__version__, torch.__version__, transformers.__version__)"],
                              capture_output=True, text=True, env=server_environment())
    results["env_versions"] = versions.stdout.strip() or versions.stderr[-300:]


def server_is_ready():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as response:
            return response.status == 200
    except Exception:
        return False


def start_server(model_dir, extra_args, attempt_number):
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
               "--model", model_dir, "--served-model-name", "qwen", "--host", "127.0.0.1", "--port", str(PORT),
               "--tensor-parallel-size", "4", "--max-model-len", "65536",
               "--gpu-memory-utilization", "0.90", "--max-num-seqs", "16",
               "--reasoning-parser", "qwen3", "--generation-config", "vllm", "--enable-prefix-caching",
               *extra_args]
    log_path = f"/kaggle/working/vllm_server_{attempt_number}.log"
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
            return None
        if server_is_ready():
            return process
        time.sleep(10)
    process.kill()
    subprocess.run(["pkill", "-f", "vllm.entrypoints"], check=False)
    return None


SERVER_OPTION_LADDER = [
    ["--kv-cache-dtype", "fp8", "--language-model-only",
     "--speculative-config", '{"method": "qwen3_5_mtp", "num_speculative_tokens": 2}'],
    ["--kv-cache-dtype", "fp8", "--language-model-only"],
    ["--kv-cache-dtype", "fp8"],
    [],
]


# ---------------- prompts, parsing, scoring ----------------

def grid_json(grid):
    return "[" + ", ".join(json.dumps(row) for row in grid) + "]"


def build_prompt(task, test_index):
    parts = ["You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n",
             "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern "
             "or transformation in the training examples that maps the input to the output, then apply that "
             "pattern to the test input to give a final output.\n",
             "Respond in the format of the training output examples\n",
             "--Training Examples--"]
    for number, pair in enumerate(task["train"]):
        parts.append(f"--Example {number}-- \n\n INPUT: \n\n{grid_json(pair['input'])}\n\n"
                     f"OUTPUT: \n\n{grid_json(pair['output'])}\n")
    parts.append("--End of Training Examples--\n")
    parts.append(f"--Test Input--\n{grid_json(task['test'][test_index]['input'])}\n--End of Test Input--\n")
    parts.append("Your response:")
    return "\n".join(parts)


def parse_grid(text):
    if not text:
        return None
    candidates = re.findall(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", text)
    for candidate in reversed(candidates):
        try:
            grid = json.loads(candidate)
        except ValueError:
            continue
        if (isinstance(grid, list) and grid and all(isinstance(row, list) and row for row in grid)
                and len({len(row) for row in grid}) == 1
                and all(isinstance(v, int) and 0 <= v <= 9 for row in grid for v in row)):
            return grid
    return None


def request_completion(messages, effort, stop_at):
    payload = {"model": "qwen", "messages": messages, "max_tokens": MAX_TOKENS,
               "temperature": 1.0, "top_p": 0.95, "top_k": 20,
               "chat_template_kwargs": {"reasoning_effort": effort}}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    timeout = max(30.0, stop_at - time.time())
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def run_one(job):
    task_id, test_index, effort, task, answer, stop_at = job
    record = {"task": task_id, "test_index": test_index, "effort": effort, "t_start": time.time() - START}
    try:
        reply = request_completion([{"role": "user", "content": build_prompt(task, test_index)}], effort, stop_at)
        choice = reply["choices"][0]
        content = choice["message"].get("content") or ""
        grid = parse_grid(content)
        record.update({
            "t_end": time.time() - START,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": reply["usage"]["prompt_tokens"],
            "completion_tokens": reply["usage"]["completion_tokens"],
            "parsed": grid is not None,
            "correct": grid == answer,
            "answer_tail": content[-300:],
        })
    except Exception as error:
        record.update({"t_end": time.time() - START, "error": repr(error)[:300]})
    results["requests"].append(record)
    log(f"done {task_id}_{test_index} [{effort}] -> {record.get('completion_tokens')} tokens, "
        f"correct={record.get('correct')} {record.get('error', '')}")
    save()
    return record


def poll_metrics(stop_event):
    pattern = re.compile(r"^vllm:generation_tokens_total(?:\{[^}]*\})?\s+([\d.e+]+)", re.M)
    running_pattern = re.compile(r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([\d.e+]+)", re.M)
    while not stop_event.is_set():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5) as response:
                text = response.read().decode()
            generated = sum(float(value) for value in pattern.findall(text))
            running = sum(float(value) for value in running_pattern.findall(text))
            memory = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            results["metrics"].append({"t": time.time() - START, "generated": generated, "running": running,
                                       "gpu_memory_mib": memory.strip().replace("\n", " | ")})
        except Exception as error:
            results["metrics"].append({"t": time.time() - START, "error": repr(error)[:120]})
        stop_event.wait(15)


def main():
    log(f"python {sys.version.split()[0]}")
    if sys.version_info[:2] != (3, 12):
        results["errors"].append("wheelhouse requires Python 3.12")
    data_file = find_one("/kaggle/input/**/arc-agi_evaluation_challenges.json")
    challenges = json.load(open(data_file))
    solutions = json.load(open(data_file.replace("challenges", "solutions")))
    model_dir = os.path.dirname(find_one("/kaggle/input/**/qwen3-8-27b-fp8-official/**/config.json"))
    wheelhouse = os.path.dirname(find_one("/kaggle/input/**/arc3-vllm-h100-wheelhouse-v3/**/requirements.lock"))
    log(f"model_dir={model_dir} wheelhouse={wheelhouse}")

    verification = {}

    def verify_in_background():
        t0 = time.time()
        checked, bad = verify_weights(model_dir)
        verification.update({"checked": checked, "bad": bad, "seconds": time.time() - t0})

    verifier = threading.Thread(target=verify_in_background)
    verifier.start()
    t0 = time.time()
    install_vllm(wheelhouse, verified_extra_wheels())
    results["install_seconds"] = time.time() - t0
    log(f"vLLM installed in {results['install_seconds']:.0f}s: {results['env_versions']}")
    verifier.join()
    results["weights_verification"] = verification
    log(f"weights verified: {verification['checked']} files, problems: {verification['bad']}")
    if verification["bad"]:
        results["errors"].append("weight verification failed - aborting")
        save()
        return

    process = None
    for option_index, extra in enumerate(SERVER_OPTION_LADDER):
        if time.time() > GLOBAL_DEADLINE - 15 * 60:
            log("not enough time left to try another server option")
            break
        t0 = time.time()
        process = start_server(model_dir, extra, option_index)
        if process is not None:
            results["server_options"] = extra
            results["server_start_seconds"] = time.time() - t0
            log(f"server up with option set {option_index} in {results['server_start_seconds']:.0f}s: {extra}")
            break
        log(f"option set {option_index} failed after {time.time() - t0:.0f}s")
    if process is None:
        results["errors"].append("no server option set started")
        save()
        return

    stop_at = min(time.time() + GENERATION_SECONDS, GLOBAL_DEADLINE)
    jobs = []
    for effort, task_ids in (("low", LOW_TASKS), ("xhigh", XHIGH_TASKS)):
        for task_id in task_ids:
            for test_index in range(len(challenges[task_id]["test"])):
                jobs.append((task_id, test_index, effort, challenges[task_id],
                             solutions[task_id][test_index], stop_at))
    stop_event = threading.Event()
    poller = threading.Thread(target=poll_metrics, args=(stop_event,))
    poller.start()
    results["generation_started"] = time.time() - START
    with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
        list(executor.map(run_one, jobs))
    stop_event.set()
    poller.join()
    results["generation_ended"] = time.time() - START
    process.kill()

    capacity_lines = []
    for server_log in glob.glob("/kaggle/working/vllm_server_*.log"):
        for line in open(server_log, errors="replace"):
            if re.search(r"Maximum concurrency|KV cache|GPU blocks|Model loading took|memory", line):
                capacity_lines.append(line.strip()[-220:])
    results["server_capacity_log"] = capacity_lines[-25:]

    finished = [r for r in results["requests"] if "completion_tokens" in r]
    low_correct_tasks = {r["task"] for r in finished if r["effort"] == "low" and r.get("correct")}
    results["summary"] = {
        "requests": len(jobs), "finished": len(finished),
        "low_tasks_correct_any_output": sorted(low_correct_tasks),
        "reproduced_arc_prize_low": len(low_correct_tasks & ARC_PRIZE_LOW_SOLVED),
        "xhigh_correct": sorted({r["task"] for r in finished if r["effort"] == "xhigh" and r.get("correct")}),
    }
    log(f"summary: {results['summary']}")
    save()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        results["errors"].append(repr(error))
        log(f"FATAL {error!r}")
    finally:
        save()
        subprocess.run(["pkill", "-f", "vllm.entrypoints"], check=False)
        shutil.rmtree(SITE_DIR, ignore_errors=True)
