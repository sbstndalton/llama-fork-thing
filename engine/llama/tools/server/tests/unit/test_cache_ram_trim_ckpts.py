import math
import os
import random
import re
import pytest
from utils import ServerProcess

# End-to-end test of --cache-ram-trim-ckpts on a tiny hybrid (recurrent + attention) model.
# Requires LLAMA_TRIM_CKPTS_MODEL pointing to a hybrid GGUF (e.g. qwen4exp-moe.gguf from test-llama-archs).

MODEL_ENV = "LLAMA_TRIM_CKPTS_MODEL"


def _make_toks(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    # Keep token ids in [2, 120] so they stay inside tiny test-llama-archs vocab (128) and avoid EOS/BOS (0/1).
    return [rng.randint(2, 120) for _ in range(n)]


def _make_server(model_path: str, log_path: str, cache_ram: int, trim_ckpts: int | None) -> ServerProcess:
    srv = ServerProcess()
    srv.offline = True
    srv.model_hf_repo = None
    srv.model_hf_file = None
    srv.model_file = model_path
    srv.n_ctx = 1024
    # the tiny model was made for 256 tokens and the server caps a slot at that
    srv.override_kv = "qwen4exp.context_length=int:1024"
    srv.n_slots = 1
    srv.n_batch = 64
    srv.n_ubatch = 16
    srv.n_threads = 3
    srv.n_predict = -1
    srv.temperature = 0.0
    srv.seed = 42
    srv.debug = True
    srv.cache_ram = cache_ram
    srv.cache_ram_trim_ckpts = trim_ckpts
    srv.log_path = log_path
    return srv


def _complete(srv: ServerProcess, prompt: list[int], n_predict: int = 4, cache_prompt: bool = True) -> dict:
    res = srv.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "n_predict": n_predict,
        "ignore_eos": True,
        "cache_prompt": cache_prompt,
        "return_tokens": True,
    })
    assert res.status_code == 200, f"status={res.status_code} body={res.body}"
    return res.body


def _parse_cache_entries(log_text: str) -> list[tuple[int, int, float]]:
    # Return (n_tokens, n_ckpts, mib) from the last cache state block in the log.
    blocks = re.split(r" - cache state: ", log_text)
    if len(blocks) < 2:
        return []
    last = blocks[-1]
    entries = []
    for m in re.finditer(r"prompt 0x[0-9a-fA-F]+:\s+(\d+) tokens, checkpoints:\s+(\d+),\s+([\d.]+) MiB", last):
        entries.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
    return entries


def _parse_evicted_tokens(log_text: str) -> list[int]:
    return [int(m.group(1)) for m in re.finditer(r"removing the cheapest entry \((\d+) tokens,", log_text)]


def _parse_trim_lines(log_text: str) -> list[tuple[int, float]]:
    return [
        (int(m.group(1)), float(m.group(2)))
        for m in re.finditer(r"trimmed (\d+) context checkpoint\(s\) \(([\d.]+) MiB\)", log_text)
    ]


@pytest.fixture(scope="module")
def hybrid_env(tmp_path_factory):
    model_path = os.environ.get(MODEL_ENV, "")
    if not model_path or not os.path.isfile(model_path):
        pytest.skip(f"set {MODEL_ENV} to a hybrid GGUF model (e.g. qwen4exp-moe.gguf)")

    work = tmp_path_factory.mktemp("trim_ckpts")

    # 1. Probe exact checkpoint and prompt sizes for this hybrid model.
    probe_log = str(work / "probe.log")
    srv = _make_server(model_path, probe_log, cache_ram=64, trim_ckpts=0)
    srv.start()
    try:
        # Grow a multi-turn chat so it accumulates ~20 checkpoints (2 per turn with n_ubatch=16).
        turns: list[list[int]] = []
        cur = _make_toks(100, 48)
        for t in range(14):
            turns.append(list(cur))
            body = _complete(srv, cur, n_predict=1)
            gen = [tok for tok in body["tokens"] if 0 <= tok < 128]
            cur = cur + gen + _make_toks(200 + t, 22)
        long_full = list(turns[-1])

        # Flush long chat with a compact 1-turn competitor, then flush competitor with a tiny prompt.
        comp0 = _make_toks(500, 240)
        _complete(srv, comp0, n_predict=1)
        _complete(srv, _make_toks(900, 32), n_predict=1)
    finally:
        srv.stop()

    with open(probe_log, errors="replace") as f:
        log_text = f.read()

    entries = _parse_cache_entries(log_text)
    assert len(entries) >= 2, f"expected >=2 cached entries in probe, got {entries}"

    long_entry = min(entries, key=lambda e: abs(e[0] - len(long_full)))
    comp_entry = min([e for e in entries if e != long_entry], key=lambda e: abs(e[0] - len(comp0)))
    long_tok, long_ckpts, long_mib = long_entry
    comp_tok, comp_ckpts, comp_mib = comp_entry

    ckpt_sizes = [float(m.group(1)) for m in re.finditer(r"created context checkpoint .*?size = ([\d.]+) MiB", log_text)]
    assert ckpt_sizes, "probe did not create any context checkpoints (is the model hybrid/recurrent?)"
    ckpt_mib = sum(ckpt_sizes) / len(ckpt_sizes)

    assert long_ckpts >= 10, f"expected >=10 checkpoints on long chat, got {long_ckpts}"
    assert comp_ckpts <= 4, f"expected compact competitor with <=4 checkpoints, got {comp_ckpts}"

    # Pick an integer cache_ram_mib and competitor count where:
    # - untrimmed long chat fits initially (long_mib <= cache_ram_mib)
    # - untrimmed long chat + competitors > cache_ram_mib (so switch-off evicts long chat, which has lowest prio)
    # - trimmed long chat (3 ckpts) + competitors <= cache_ram_mib - margin (so switch-on keeps long chat!)
    trimmed_long_mib = long_mib - (long_ckpts - 3) * ckpt_mib
    savings_mib = long_mib - trimmed_long_mib
    assert savings_mib > comp_mib + 0.05, (
        f"trim savings ({savings_mib:.3f} MiB) must exceed 1 competitor ({comp_mib:.3f} MiB); "
        f"long=({long_tok},{long_ckpts},{long_mib:.3f}), comp=({comp_tok},{comp_ckpts},{comp_mib:.3f}), ckpt={ckpt_mib:.3f}"
    )

    cache_ram_mib = max(1, math.ceil(long_mib + 0.05))
    slack = cache_ram_mib - long_mib
    n_comp = max(1, int(math.floor(slack / comp_mib)) + 1)
    assert long_mib + n_comp * comp_mib > cache_ram_mib
    assert trimmed_long_mib + n_comp * comp_mib < cache_ram_mib - 0.02

    # 2. Fresh baseline (cache_ram = 0) for exact token comparison.
    cont_prompt = long_full + [111, 112, 113, 114]
    # Cut back to 40 % of the chat: the cache only brings a chat back if at least a quarter of it is still wanted
    # (server_prompt_is_better_match). All checkpoints in between are trimmed, so the oldest one must do.
    n_early = int(len(long_full) * 0.4)
    early_prompt = long_full[:n_early] + [105, 106, 107, 108]

    fresh_log = str(work / "fresh.log")
    srv = _make_server(model_path, fresh_log, cache_ram=0, trim_ckpts=0)
    srv.start()
    try:
        fresh_cont = _complete(srv, cont_prompt, n_predict=8, cache_prompt=False)["tokens"]
        fresh_early = _complete(srv, early_prompt, n_predict=8, cache_prompt=False)["tokens"]
    finally:
        srv.stop()

    return {
        "model_path": model_path,
        "turns": turns,
        "long_full": long_full,
        "cont_prompt": cont_prompt,
        "early_prompt": early_prompt,
        "fresh_cont": fresh_cont,
        "fresh_early": fresh_early,
        "cache_ram_mib": cache_ram_mib,
        "n_comp": n_comp,
    }


def _run_pressure(srv: ServerProcess, env: dict):
    for p in env["turns"]:
        _complete(srv, p, n_predict=1)
    for i in range(env["n_comp"]):
        _complete(srv, _make_toks(600 + i, 240), n_predict=1)
    # Flush the last competitor into the prompt cache.
    _complete(srv, _make_toks(950, 32), n_predict=1)


def test_trim_off_matches_today(hybrid_env, tmp_path):
    evicted_by_mode = {}
    for label, flag in [("default", None), ("zero", 0)]:
        log_path = str(tmp_path / f"off_{label}.log")
        srv = _make_server(hybrid_env["model_path"], log_path, hybrid_env["cache_ram_mib"], flag)
        srv.start()
        try:
            _run_pressure(srv, hybrid_env)
            res = _complete(srv, hybrid_env["cont_prompt"], n_predict=8)
            cn = res["timings"]["cache_n"]
            assert cn == 0, f"expected long chat evicted when trim={flag}, got cache_n={cn}"
            assert res["tokens"] == hybrid_env["fresh_cont"]
        finally:
            srv.stop()

        with open(log_path, errors="replace") as f:
            txt = f.read()
        assert _parse_trim_lines(txt) == [], f"unexpected trim log when trim={flag}"
        evicted = _parse_evicted_tokens(txt)
        assert any(abs(tok - len(hybrid_env["long_full"])) <= 4 for tok in evicted), f"long chat not in evictions: {evicted}"
        evicted_by_mode[label] = evicted

    assert evicted_by_mode["default"] == evicted_by_mode["zero"]


def test_trim_on_keeps_long_chat_and_early_cutback(hybrid_env, tmp_path):
    # Part 1: long chat is kept under pressure, comes back from cache, and matches fresh read.
    log_cont = str(tmp_path / "on_cont.log")
    srv = _make_server(hybrid_env["model_path"], log_cont, hybrid_env["cache_ram_mib"], 3)
    srv.start()
    try:
        _run_pressure(srv, hybrid_env)
        res = _complete(srv, hybrid_env["cont_prompt"], n_predict=8)
        cn = res["timings"]["cache_n"]
        assert cn >= len(hybrid_env["long_full"]) - 4, (
            f"expected long chat restored from cache, got cache_n={cn} vs {len(hybrid_env['long_full'])}"
        )
        assert res["tokens"] == hybrid_env["fresh_cont"]
    finally:
        srv.stop()

    with open(log_cont, errors="replace") as f:
        txt = f.read()
    trims = _parse_trim_lines(txt)
    assert trims, "expected checkpoint trim log line when --cache-ram-trim-ckpts 3 is active"
    assert all(n >= 1 and mib > 0.0 for n, mib in trims), f"bad trim log values: {trims}"
    # Quiet logging: at most one trim line per alloc/save, never one per dropped checkpoint.
    assert any(n > 1 for n, _ in trims) or len(trims) <= hybrid_env["n_comp"] + 1
    evicted = _parse_evicted_tokens(txt)
    assert not any(abs(tok - len(hybrid_env["long_full"])) <= 4 for tok in evicted), f"long chat should not be evicted: {evicted}"

    # Part 2: cutting back to an early message uses the preserved oldest checkpoint and matches fresh read.
    log_early = str(tmp_path / "on_early.log")
    srv = _make_server(hybrid_env["model_path"], log_early, hybrid_env["cache_ram_mib"], 3)
    srv.start()
    try:
        _run_pressure(srv, hybrid_env)
        res = _complete(srv, hybrid_env["early_prompt"], n_predict=8)
        cn = res["timings"]["cache_n"]
        assert cn >= 20, f"expected early rollback to hit oldest checkpoint, got cache_n={cn}"
        assert res["tokens"] == hybrid_env["fresh_early"]
    finally:
        srv.stop()
