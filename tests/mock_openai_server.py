"""A small stand-in for vLLM's OpenAI-compatible server, for testing the E2b kernel without a GPU.

Tokenizer: special tags, then "word + trailing whitespace" pieces, then bare whitespace; one piece = one token.
Chat requests are answered from a script keyed by a string found in the user message. A scripted reasoning is a
list of words; the word "GRID=<json>" plants an answer. Script entry options: "content", "finish_reason", "status"
(an HTTP error), "no_think_end" (the reply ends inside the thinking: empty content, no '</think>'), "attempts" (a list
of entries used for the 1st, 2nd, ... request with that key). A forced-answer request (/v1/completions with token
ids) answers with the last GRID planted inside the reasoning it was given, so tests can check the budget truncation.
prompt_logprobs returns deterministic pseudo log-probabilities (shifted slightly by `numerics`); /metrics reports
prefix-cache counters from a simulated block cache, like vLLM's.
"""
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PIECE = re.compile(r"<think>|</think>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|\S+\s*|\s+")


class MockState:

    def __init__(self, script, supports_token_ids=True, template_opens_think=False, delay=0.0,
                 split_think_end=False, numerics="fp8", eos_in_ids=True, block=16, fail_completion=None,
                 tokenizer_of=None):
        self.script = script
        self.supports_token_ids = supports_token_ids
        self.template_opens_think = template_opens_think
        self.delay = delay
        self.split_think_end = split_think_end      # simulate a tokenizer where '</think>' is two tokens
        self.numerics = numerics                    # "fp8" or "bf16": shifts prompt_logprobs a little
        self.eos_in_ids = eos_in_ids                # returned token ids end with <|im_end|> after a stop
        self.block = block
        self.fail_completion = fail_completion      # callable(request, ids) -> True to answer HTTP 500
        self.vocab, self.pieces = {}, []
        self.lock = threading.Lock()
        if tokenizer_of is not None:                # a restarted server keeps the same tokenizer
            self.vocab, self.pieces, self.lock = tokenizer_of.vocab, tokenizer_of.pieces, tokenizer_of.lock
        self.generated_total = 0
        self.running = 0
        self.queries = self.hits = 0
        self.cached = set()
        self.counts = {}
        self.chat_requests = []
        self.completion_requests = []

    def tokenize(self, text):
        ids = []
        pieces = []
        for piece in PIECE.findall(text):
            pieces += ["</", "think>"] if (piece == "</think>" and self.split_think_end) else [piece]
        with self.lock:
            for piece in pieces:
                if piece not in self.vocab:
                    self.vocab[piece] = len(self.pieces)
                    self.pieces.append(piece)
                ids.append(self.vocab[piece])
        return ids

    def detokenize(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def template(self, messages):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n" + ("<think>\n" if self.template_opens_think else "")

    def cache(self, ids, salt=None):
        """vLLM-like block prefix cache: count hits on full blocks already seen, then remember all full blocks."""
        with self.lock:
            key, hit, missed = (salt,), 0, False
            for start in range(0, len(ids) - len(ids) % self.block, self.block):
                key = hash((key, tuple(ids[start:start + self.block])))
                if not missed and key in self.cached:
                    hit = start + self.block
                else:
                    missed = True
                self.cached.add(key)
            self.queries += len(ids)
            self.hits += hit
        return hit

    def next_token_top(self, ids, k):
        """Top-k next-token log-probabilities after `ids`; the most likely token moves with the position."""
        shift = 0.002 if self.numerics == "fp8" else 0.0
        candidates = list(range(min(len(self.pieces), k)))
        start = len(ids) % max(1, len(candidates))
        ordered = candidates[start:] + candidates[:start]
        return [(token, -0.2 - 0.5 * rank - shift) for rank, token in enumerate(ordered)]

    def prompt_logprobs(self, ids, k):
        """Position 0 is None; elsewhere the actual token is the most likely, then k fixed alternatives."""
        rows = [None]
        shift = 0.002 if self.numerics == "fp8" else 0.0
        alternatives = list(range(min(len(self.pieces), k + 1)))
        for position in range(1, len(ids)):
            actual = ids[position]
            entry = {str(actual): {"logprob": -0.05 - shift * (position % 3), "rank": 1,
                                   "decoded_token": self.pieces[actual]}}
            rank = 2
            for alternative in alternatives:
                if alternative == actual or rank > k:
                    continue
                entry[str(alternative)] = {"logprob": -3.0 - 0.25 * rank - shift, "rank": rank,
                                           "decoded_token": self.pieces[alternative]}
                rank += 1
            rows.append(entry)
        return rows


def make_handler(state):

    class Handler(BaseHTTPRequestHandler):

        def log_message(self, *args):
            pass

        def reply(self, status, body, content_type="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                return self.reply(200, {"data": [{"id": "qwen"}]})
            if self.path == "/metrics":
                lines = [f'vllm:generation_tokens_total{{model_name="qwen"}} {state.generated_total}',
                         f'vllm:num_requests_running{{model_name="qwen"}} {state.running}',
                         'vllm:num_requests_waiting{model_name="qwen"} 0',
                         'vllm:kv_cache_usage_perc{model_name="qwen"} 0.25',
                         'vllm:num_preemptions_total{model_name="qwen"} 0',
                         f'vllm:prefix_cache_queries_total{{model_name="qwen"}} {state.queries}',
                         f'vllm:prefix_cache_hits_total{{model_name="qwen"}} {state.hits}',
                         'vllm:spec_decode_num_accepted_tokens_total{model_name="qwen"} 0',
                         'vllm:spec_decode_num_draft_tokens_total{model_name="qwen"} 0']
                return self.reply(200, "\n".join(lines) + "\n", "text/plain")
            return self.reply(404, {"error": "not found"})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                if "messages" in request:
                    return self.reply(200, {"tokens": state.tokenize(state.template(request["messages"]))})
                return self.reply(200, {"tokens": state.tokenize(request["prompt"])})
            if self.path == "/detokenize":
                return self.reply(200, {"prompt": state.detokenize(request["tokens"])})
            if self.path == "/v1/chat/completions":
                return self.chat(request)
            if self.path == "/v1/completions":
                return self.completion(request)
            return self.reply(404, {"error": "not found"})

        def chat(self, request):
            state.chat_requests.append(request)
            if request.get("return_token_ids") and not state.supports_token_ids:
                return self.reply(400, {"error": "return_token_ids not supported"})
            user = request["messages"][-1]["content"]
            key = next((k for k in state.script if k in user), None)
            entry = state.script.get(key, {"reasoning": ["ok"], "content": "[[1]]", "finish_reason": "stop"})
            with state.lock:
                count = state.counts.get(key, 0)
                state.counts[key] = count + 1
            if entry.get("attempts"):
                entry = entry["attempts"][min(count, len(entry["attempts"]) - 1)]
            if entry.get("status"):
                return self.reply(entry["status"], {"error": "scripted failure"})
            state.running += 1
            try:
                time.sleep(state.delay)
                reasoning = " ".join(entry["reasoning"])
                prompt_ids = state.tokenize(state.template(request["messages"]))
                generated = [] if state.template_opens_think else state.tokenize("<think>")
                generated += state.tokenize(reasoning)
                content = None
                if entry["finish_reason"] == "stop":
                    if not entry.get("no_think_end"):
                        content = entry["content"]
                        generated += state.tokenize("</think>") + state.tokenize("\n\n" + content)
                    if state.eos_in_ids:
                        generated += state.tokenize("<|im_end|>")
                state.cache(prompt_ids + generated)
                state.generated_total += len(generated)
                body = {"choices": [{"message": {"role": "assistant", "content": content,
                                                 "reasoning_content": reasoning},
                                     "finish_reason": entry["finish_reason"]}],
                        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(generated)}}
                if request.get("return_token_ids"):
                    body["prompt_token_ids"] = prompt_ids
                    body["choices"][0]["token_ids"] = generated
                return self.reply(200, body)
            finally:
                state.running -= 1

        def completion(self, request):
            state.completion_requests.append(request)
            prompt = request["prompt"]
            ids = prompt if isinstance(prompt, list) else state.tokenize(prompt)
            if state.fail_completion and state.fail_completion(request, ids):
                return self.reply(500, {"error": "scripted completion failure"})
            cached = 0
            if not request.get("prompt_logprobs"):           # like vLLM: prompt_logprobs bypass the cache
                cached = state.cache(ids, request.get("cache_salt"))
            text = state.detokenize(ids)
            if request.get("ignore_eos"):
                out_ids = state.tokenize("x ") * request["max_tokens"]
                answer, finish = "x " * request["max_tokens"], "length"
            else:
                reasoning = text[text.rfind("<think>") + len("<think>"):] if "<think>" in text else text
                reasoning = reasoning[:reasoning.rfind("</think>")] if "</think>" in reasoning else reasoning
                grids = re.findall(r"GRID=(\[\[[^\s]*\]\])", reasoning)
                answer = f"The answer is:\n{grids[-1]}" if grids else "I am not sure."
                out_ids, finish = state.tokenize(answer)[:request["max_tokens"]], "stop"
            state.generated_total += len(out_ids)
            choice = {"text": answer, "finish_reason": finish}
            if request.get("prompt_logprobs"):
                choice["prompt_logprobs"] = state.prompt_logprobs(ids, request["prompt_logprobs"])
            if request.get("logprobs"):
                top = state.next_token_top(ids, request["logprobs"])
                name = ((lambda t: f"token_id:{t}") if request.get("return_tokens_as_token_ids")
                        else (lambda t: state.pieces[t]))
                choice["logprobs"] = {"tokens": [name(top[0][0])], "token_logprobs": [top[0][1]],
                                      "top_logprobs": [{name(t): lp for t, lp in top}], "text_offset": [0]}
            if request.get("return_token_ids"):
                choice["token_ids"] = out_ids
                choice["prompt_token_ids"] = ids
            usage = {"prompt_tokens": len(ids), "completion_tokens": len(out_ids)}
            if cached:                                       # like --enable-prompt-tokens-details (omitted when 0)
                usage["prompt_tokens_details"] = {"cached_tokens": cached}
            return self.reply(200, {"choices": [choice], "usage": usage})

    return Handler


def start(script, **options):
    state = MockState(script, **options)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state, f"http://127.0.0.1:{server.server_address[1]}"
