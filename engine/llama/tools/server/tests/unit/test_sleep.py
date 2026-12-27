import os
import pytest
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


def is_sleeping(server: ServerProcess) -> bool:
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    return res.body["is_sleeping"]


def wait_for_sleep(server: ServerProcess, timeout: float = 10.0):
    start = time.time()
    while time.time() - start < timeout:
        if is_sleeping(server):
            return
        time.sleep(0.1)
    raise TimeoutError("server did not go to sleep")


def fetch_metrics(server: ServerProcess) -> str:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    assert isinstance(res.body, str)
    return res.body


def get_metric(text: str, name: str) -> float:
    prefix = f"llamacpp:{name} "
    values = [ln for ln in text.splitlines() if ln.startswith(prefix)]
    assert len(values) == 1, f"{name} not found in metrics"
    return float(values[0][len(prefix):])


def test_server_sleep():
    global server
    server.sleep_idle_seconds = 1
    server.start()

    wait_for_sleep(server)

    # make sure these endpoints are still responsive after sleep
    res = server.make_request("GET", "/health")
    assert res.status_code == 200
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["is_sleeping"] == True
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    assert len(res.body["data"]) == 1
    assert res.body["data"][0]["id"] == server.model_alias

    # make a generation request to wake up the server
    res = server.make_request("POST", "/completion", data={
        "n_predict": 1,
        "prompt": "Hello",
    })
    assert res.status_code == 200

    # it should no longer be sleeping
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["is_sleeping"] == False


def test_server_sleep_read_only_endpoints():
    global server
    server.sleep_idle_seconds = 1
    server.server_metrics = True
    server.start()

    res = server.make_request("POST", "/completion", data={
        "n_predict": 4,
        "prompt": "Hello",
    })
    assert res.status_code == 200

    # the first scrape resets the throughput buckets, so that the second one reports
    # the same zero rates as the snapshot taken on entering sleep
    fetch_metrics(server)
    metrics_awake = fetch_metrics(server)
    assert get_metric(metrics_awake, "tokens_predicted_total") > 0

    wait_for_sleep(server)

    # during sleep, metrics are served from the snapshot taken right before sleeping
    assert fetch_metrics(server) == metrics_awake

    # scraping /metrics must not wake the server up
    assert is_sleeping(server)


def test_server_sleep_metrics_buckets():
    global server
    server.sleep_idle_seconds = 1
    server.server_metrics = True
    server.start()

    res = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "Hello",
    })
    assert res.status_code == 200

    wait_for_sleep(server)

    # the first scrape reports the throughput of the last generation
    assert get_metric(fetch_metrics(server), "predicted_tokens_seconds") > 0

    # nothing runs while sleeping, so the next scrapes report an empty window
    assert get_metric(fetch_metrics(server), "predicted_tokens_seconds") == 0
    assert is_sleeping(server)

    # waking up must not report the buckets again
    res = server.make_request("POST", "/tokenize", data={"content": "Hello"})
    assert res.status_code == 200
    assert is_sleeping(server) == False
    assert get_metric(fetch_metrics(server), "predicted_tokens_seconds") == 0


def test_server_sleep_token_counting_wake():
    global server
    server.sleep_idle_seconds = 1
    server.start()

    wait_for_sleep(server)
    assert is_sleeping(server)

    res = server.make_request("POST", "/chat/completions/input_tokens", data={
        "messages": [
            {"role": "user", "content": "Hello world"}
        ]
    })
    assert res.status_code == 200
    assert res.body["input_tokens"] > 0
    assert is_sleeping(server) == False

    wait_for_sleep(server)
    assert is_sleeping(server)

    res = server.make_request("POST", "/v1/responses/input_tokens", data={
        "input": "Hello world"
    })
    assert res.status_code == 200
    assert res.body["input_tokens"] > 0
    assert is_sleeping(server) == False

    wait_for_sleep(server)
    assert is_sleeping(server)

    res = server.make_request("POST", "/v1/messages/count_tokens", data={
        "messages": [
            {"role": "user", "content": "Hello world"}
        ]
    })
    assert res.status_code == 200
    assert res.body["input_tokens"] > 0
    assert is_sleeping(server) == False


# --sleep-keep-cache

def complete(prompt: list[int], n_predict: int = 8, id_slot: int = -1, **params):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "id_slot": id_slot,
        "ignore_eos": True,
        "cache_prompt": True,
        "temperature": 0.0,
        "return_tokens": True,
        **params,
    })
    assert res.status_code == 200
    return res.body


def use_sleep_cache(keep: bool = True):
    global server
    server.sleep_idle_seconds = 1
    server.sleep_keep_cache = keep
    server.cache_ram = 100
    server.n_ctx = 1024
    server.n_slots = 2
    server.kv_unified = True


def use_draft():
    global server
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 7


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("keep", [False, True])
def test_sleep_keep_cache(keep: bool, draft: bool):
    global server
    use_sleep_cache(keep)
    if draft:
        use_draft()
    server.start()
    first = complete([100] * 300)
    chat = [100] * 300 + first["tokens"] + [200] * 20

    # the same request without a sleep in between
    awake = complete(chat)
    assert awake["timings"]["cache_n"] >= 300

    for _ in range(3):
        wait_for_sleep(server)
        again = complete(chat)
        assert again["tokens"] == awake["tokens"]
        if keep:
            assert again["timings"]["cache_n"] >= len(chat) - 1
        else:
            assert again["timings"]["cache_n"] == 0


# both slots, and the older chats that were in the cache already
def test_sleep_keep_cache_keeps_every_chat():
    global server
    use_sleep_cache()
    server.start()
    chats = [[100 + i] * 200 for i in range(5)]
    for i, chat in enumerate(chats):
        complete(chat, id_slot=i % 2)
    wait_for_sleep(server)
    for i, chat in enumerate(chats):
        assert complete(chat + [300] * 5, id_slot=i % 2)["timings"]["cache_n"] >= 200, i


# the limit of --cache-ram also holds for what is kept
def test_sleep_keep_cache_respects_the_limit(tmp_path):
    global server
    use_sleep_cache()
    server.cache_ram = 1  # MiB, enough for a few of these
    server.log_path = str(tmp_path / "server.log")
    server.start()
    chats = [[100 + i] * 400 for i in range(8)]
    for chat in chats:
        complete(chat)
    wait_for_sleep(server)
    assert complete(chats[-1] + [300] * 5)["timings"]["cache_n"] >= 400
    assert complete(chats[0] + [300] * 5)["timings"]["cache_n"] < 400
    server.stop()  # writes the rest of the log
    with open(server.log_path, errors="replace") as f:
        kept = [line for line in f if "prompts from before sleeping" in line]
    assert len(kept) == 1
    assert 0 < float(kept[0].split(",")[-1].split()[0]) <= 1.0


def test_sleep_keep_cache_needs_the_prompt_cache():
    global server
    use_sleep_cache()
    server.cache_ram = 0
    server.start()
    complete([100] * 300)
    wait_for_sleep(server)
    assert complete([100] * 300 + [200])["timings"]["cache_n"] == 0


MODEL_URL  = "https://huggingface.co/ggml-org-dev/test-model-stories260K/resolve/main/stories260K-f32.gguf"
GEMMA_URL  = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/tinygemma3-Q8_0.gguf"
MMPROJ_URL = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/mmproj-tinygemma3.gguf"
LORA_URL   = "https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf"


def replace_weights(path: Path):
    """Another model under the same name: the same layout, but the last weights have the other sign."""
    data = bytearray(path.read_bytes())
    for i in range(len(data) - min(65536, len(data) // 2 // 4 * 4) + 3, len(data), 4):
        data[i] ^= 0x80
    new = path.with_suffix(".new")
    new.write_bytes(data)
    os.replace(new, path)


# a model that is replaced, while the server sleeps or before that, does not get the states of the old one
@pytest.mark.parametrize("what", ["model", "last file of a split model", "draft model"])
@pytest.mark.parametrize("awake", [False, True])
def test_sleep_keep_cache_model_replaced(what: str, awake: bool, tmp_path):
    global server
    use_sleep_cache()
    model = replaced = tmp_path / "model.gguf"
    shutil.copy(download_file(MODEL_URL), model)
    if what == "last file of a split model":
        tool = Path(os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")).with_name("llama-gguf-split")
        if not tool.exists():
            pytest.skip("needs llama-gguf-split")
        subprocess.run([tool, "--split", "--split-max-tensors", "20", model, tmp_path / "part"], check=True)
        parts = sorted(tmp_path.glob("part-*.gguf"))
        assert len(parts) > 1
        model, replaced = parts[0], parts[-1]
    if what == "draft model":
        replaced = tmp_path / "draft.gguf"
        shutil.copy(model, replaced)
        server.model_draft = str(replaced)
        server.spec_type = "draft-simple"
        server.spec_draft_n_max = 7
    server.model_hf_repo = None
    server.model_file = str(model)
    server.start()

    chat = [100] * 300
    old = complete(chat)
    wait_for_sleep(server)
    assert complete(chat)["timings"]["cache_n"] > 0

    if awake:
        replace_weights(replaced)
        wait_for_sleep(server)
    else:
        wait_for_sleep(server)
        replace_weights(replaced)
    new = complete(chat)
    assert new["timings"]["cache_n"] == 0
    # a draft model changes the speed only
    assert (new["tokens"] == old["tokens"]) == (what == "draft model")
    assert new["tokens"] == complete(chat, cache_prompt=False)["tokens"]


def test_sleep_keep_cache_mmproj_replaced(tmp_path):
    global server
    server = ServerPreset.tinygemma3()
    use_sleep_cache()
    mmproj = tmp_path / "mmproj.gguf"
    shutil.copy(download_file(MMPROJ_URL), mmproj)
    server.model_hf_repo = None
    server.model_file = download_file(GEMMA_URL)
    server.mmproj_file = str(mmproj)
    server.start()

    chat = [100] * 300
    complete(chat)
    wait_for_sleep(server)
    assert complete(chat + [200])["timings"]["cache_n"] > 0

    wait_for_sleep(server)
    replace_weights(mmproj)
    assert complete(chat + [200])["timings"]["cache_n"] == 0


# with an adapter loaded nothing is kept, also at scale 0, and every answer is the one for its scale
def test_sleep_keep_cache_lora():
    global server
    server = ServerPreset.stories15m_moe()
    use_sleep_cache()
    server.lora_files = [download_file(LORA_URL)]
    server.start()

    def ask(scale: float, id_slot: int):
        return complete([100] * 300, id_slot=id_slot, lora=[{"id": 0, "scale": scale}])

    plain, adapted = ask(0.0, 0)["tokens"], ask(1.0, 1)["tokens"]
    assert plain != adapted
    for scales in [(1.0, 0.0), (0.0, 1.0)]:
        wait_for_sleep(server)
        for id_slot, scale in enumerate(scales):
            res = ask(scale, id_slot)
            assert res["tokens"] == (adapted if scale else plain)
            assert res["timings"]["cache_n"] == 0


# with --cache-disk the states of an adapter survive on the disk, as without --sleep-keep-cache
@pytest.mark.parametrize("keep", [False, True])
def test_sleep_keep_cache_lora_and_disk(keep: bool, tmp_path):
    global server
    server = ServerPreset.stories15m_moe()
    use_sleep_cache(keep)
    server.lora_files = [download_file(LORA_URL)]
    server.cache_disk = str(tmp_path)
    server.cache_disk_min_tokens = 64
    server.start()

    def ask(scale: float, id_slot: int):
        return complete([100 + id_slot] * 300, id_slot=id_slot, lora=[{"id": 0, "scale": scale}])

    first = [ask(0.0, 0)["tokens"], ask(1.0, 1)["tokens"]]
    for _ in range(3):
        wait_for_sleep(server)
        for id_slot, scale in enumerate([0.0, 1.0]):
            res = ask(scale, id_slot)
            assert res["tokens"] == first[id_slot]
            # the disk takes only what was made with the adapters as the server was started, here at scale 1
            if scale == 1.0:
                assert res["timings"]["cache_n"] > 0


# the SSD tier forgets while sleeping which prompts it must not write, the kept states remember it
@pytest.mark.skipif(sys.platform != "linux", reason="needs the SSD KV tier")
def test_sleep_keep_cache_no_persist_list(tmp_path):
    global server
    use_sleep_cache()
    server.n_ctx = 2048
    server.cache_ram = 1  # MiB, enough for a few prompts
    server.ssd_kv_dir = str(tmp_path / "ssd")
    server.ssd_kv_min_tokens = 64
    server.log_path = str(tmp_path / "server.log")
    server.start()

    private, public = [101] * 400, [102] * 400
    complete(private, id_slot=0, no_persist=True)
    # the same chat goes on in the other slot and without the mark: only the list still covers it
    complete(private + [103] * 30, id_slot=1)
    complete(public, id_slot=0)
    wait_for_sleep(server)
    # wake up and push them out of the RAM with prompts that are not written themselves
    for i in range(10):
        complete([200 + i] * 400, id_slot=i % 2, no_persist=True)
    server.stop()  # writes the rest of the log
    with open(server.log_path, errors="replace") as f:
        saves = [int(n) for n in re.findall(r"cold-spill tier closed \(saves=(\d+)", f.read())]
    assert len(saves) == 2  # when it went to sleep, and at the end
    assert sum(saves) == 1  # only the public one
