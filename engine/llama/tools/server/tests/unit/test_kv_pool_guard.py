import re
import signal
import sys
import threading
import pytest
from utils import *

# two slots share one unified pool of 512 cells, and each may use all of it

server = ServerPreset.tinyllama2()

USER = 0
BACKGROUND = 1


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 512
    server.n_slots = 2
    server.n_predict = -1
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 100
    server.kv_unified = True


SHORT_PROMPT = "The little dog ran"
LONG_PROMPT = [100] * 470  # fits its slot, but not next to a user request that grows


def complete(id_slot: int, prompt: str | list[int], n_predict: int, cache_prompt: bool = True):
    return server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "n_predict": n_predict,
        "ignore_eos": True,
        "cache_prompt": cache_prompt,
    })


def complete_both(n_user: int, n_background: int, background_prompt: str | list[int] = SHORT_PROMPT):
    return parallel_function_calls([
        (complete, (USER, "Once upon a time", n_user)),
        (complete, (BACKGROUND, background_prompt, n_background)),
    ])


# the model drafts for itself
def use_draft():
    global server
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 7


# the behavior that the guard is for: neither request exceeds its own limit, and both fail
# note: with a draft, a pool that fills up while both slots generate can also end only the slot whose draft is split,
#       so that combination has no fixed outcome
FULL_POOL = [
    # draft, n_background, background_prompt
    (False, 300, SHORT_PROMPT),
    (True, 4, LONG_PROMPT),
]


@pytest.mark.parametrize("draft,n_background,background_prompt", FULL_POOL)
def test_full_pool_fails_every_slot_by_default(draft: bool, n_background: int, background_prompt: str | list[int]):
    global server
    if draft:
        use_draft()
    server.no_kv_unified_preempt = True
    server.start()
    user, background = complete_both(300, n_background, background_prompt)
    assert user.status_code == 500
    assert background.status_code == 500
    assert "Context size has been exceeded" in user.body["error"]["message"]


@pytest.mark.parametrize("n_batch", [32, 512])
@pytest.mark.parametrize("draft,n_background,background_prompt", FULL_POOL + [(True, 300, SHORT_PROMPT)])
def test_protected_slot_survives_full_pool(n_batch: int, draft: bool, n_background: int, background_prompt: str | list[int]):
    global server
    if draft:
        use_draft()
    server.n_batch = n_batch
    server.kv_pool_protect_slot = USER
    server.start()
    user, background = complete_both(300, n_background, background_prompt)

    assert user.status_code == 200
    assert user.body["timings"]["predicted_n"] == 300
    assert user.body["truncated"] is False

    if background_prompt == LONG_PROMPT and n_batch >= len(LONG_PROMPT):
        # one batch reads the whole prompt, so this request is done before the pool is full, and then gives its cells back
        assert background.status_code == 200
    else:
        assert background.status_code == 503
        assert background.body["error"]["type"] == "unavailable_error"

    # the server goes on, and the stopped request can be sent again
    res = complete(BACKGROUND, background_prompt, n_background)
    assert res.status_code == 200
    assert res.body["timings"]["predicted_n"] == n_background


# --kv-pool-protect-slot disables --kv-unified-preempt automatically (with one log line); an explicit flag wins
def test_protect_slot_disables_preempt_by_default_and_explicit_wins(tmp_path):
    global server
    log_file = tmp_path / "protect_auto_off.log"
    server.n_batch = 32
    server.server_metrics = True
    server.kv_pool_protect_slot = USER
    server.log_path = str(log_file)
    server.start()

    user_prompt = [100] * 220
    bg_prompt   = [200] * 200
    user, background = parallel_function_calls([
        (complete, (USER, user_prompt, 120)),
        (complete, (BACKGROUND, bg_prompt, 120)),
    ])
    assert user.status_code == 200
    assert background.status_code == 503
    assert background.body["error"]["type"] == "unavailable_error"

    metrics_res = server.make_request("GET", "/metrics")
    assert metrics_res.status_code == 200
    preempts = 0.0
    for line in metrics_res.body.splitlines():
        if line.startswith("llamacpp:kv_preemptions_total "):
            preempts = float(line.split(" ", 1)[1])
    assert preempts == 0.0

    log_text = log_file.read_text(errors="replace")
    assert "disabling --kv-unified-preempt while --kv-pool-protect-slot is set" in log_text


# a preempted background slot resumes while the protected slot lies idle and fills most of the pool:
# kv_pool_need() must count the resuming slot so the idle protected slot is saved to RAM cache (no HTTP 500)
def test_resuming_preempted_slot_saves_idle_protected_slot():
    global server
    server.n_batch = 32
    server.server_metrics = True
    server.kv_pool_protect_slot = USER
    server.kv_unified_preempt = True
    server.start()

    # both slots start together (220+200=420 <= 512), grow past 512 while generating so BACKGROUND (~246 cells)
    # is paused while USER finishes at ~340 cells and lies idle; BACKGROUND resumes needing 340+246=586 > 512
    user_prompt = [100] * 220
    bg_prompt   = [200] * 200
    user, background = parallel_function_calls([
        (complete, (USER, user_prompt, 120)),
        (complete, (BACKGROUND, bg_prompt, 120)),
    ])
    assert user.status_code == 200
    assert user.body["timings"]["predicted_n"] == 120
    assert background.status_code == 200
    assert background.body["timings"]["predicted_n"] == 120

    metrics_res = server.make_request("GET", "/metrics")
    assert metrics_res.status_code == 200
    preempts = 0.0
    for line in metrics_res.body.splitlines():
        if line.startswith("llamacpp:kv_preemptions_total "):
            preempts = float(line.split(" ", 1)[1])
    assert preempts > 0

    # protected slot was saved to prompt_cache when the resuming slot needed its cells
    res = complete(USER, user_prompt, 4)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 100


# the state of the protected slot is not lost when it is idle and the other slot needs its cells
def test_idle_protected_slot_is_saved():
    global server
    server.kv_pool_protect_slot = USER
    server.start()
    user, background = complete_both(150, 450)
    assert user.status_code == 200
    assert background.status_code == 200
    assert background.body["timings"]["predicted_n"] == 450

    res = complete(USER, "Once upon a time" + user.body["content"], 4)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 100


# a prompt that is too long for any slot keeps its own error, and stops nobody
@pytest.mark.parametrize("id_slot", [USER, BACKGROUND])
def test_oversized_prompt_is_refused_as_before(id_slot: int):
    global server
    server.kv_pool_protect_slot = USER
    server.start()
    other, oversized = parallel_function_calls([
        (complete, (1 - id_slot, "Once upon a time", 300)),
        (complete, (id_slot, [100] * 600, 4)),
    ])
    assert other.status_code == 200
    assert other.body["timings"]["predicted_n"] == 300
    assert oversized.status_code == 400
    assert oversized.body["error"]["type"] == "exceed_context_size_error"


# a pool with room for both must not change
def test_guard_is_idle_when_both_fit():
    global server
    server.kv_pool_protect_slot = USER
    server.start()
    user, background = complete_both(200, 200)
    assert user.status_code == 200
    assert background.status_code == 200
    assert user.body["timings"]["predicted_n"] == 200
    assert background.body["timings"]["predicted_n"] == 200


# the server gets all these requests before it goes on, in this order
def complete_together(requests: list[tuple[int, str | list[int], int]]):
    assert server.process is not None
    server.process.send_signal(signal.SIGSTOP)
    timer = threading.Timer(0.5, server.process.send_signal, (signal.SIGCONT,))
    timer.start()
    try:
        return parallel_function_calls([(complete_after, (0.05 * i, *request)) for i, request in enumerate(requests)])
    finally:
        timer.join()


def complete_after(delay: float, id_slot: int, prompt: str | list[int], n_predict: int):
    time.sleep(delay)
    return complete(id_slot, prompt, n_predict)


needs_sigstop = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP")


# run a long request on the background slot, and send the user request while it generates
def complete_during_background(prompt: list[int], n_background: int, user_prompt: list[int], n_user: int):
    events = []
    user = []
    thread = threading.Thread(target=lambda: user.append(complete(USER, user_prompt, n_user)))
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": BACKGROUND,
        "n_predict": n_background,
        "ignore_eos": True,
        "stream": True,
    }):
        events.append(data)
        if len(events) == 3:
            thread.start()
        if "error" in data:
            break
    thread.join()
    return user[0], events[-1]


# the background slot holds more cells than its new prompt needs, and they stay while the user prompt fills every batch

# the new prompt shares a part of a saved one, but the whole entry is restored
def test_restored_cells_of_a_started_slot_are_counted():
    global server
    server.n_batch = 4  # the user prompt takes many batches
    server.n_ubatch = 4
    server.kv_pool_protect_slot = USER
    server.start()
    for i in range(5):
        assert complete(BACKGROUND, [100 + i] * 60, 180).status_code == 200

        # the start of the user request saves and clears the background slot
        background = []
        thread = threading.Thread(target=lambda: background.append(complete(BACKGROUND, [100 + i] * 61, 4)))
        last = {}
        for last in server.make_stream_request("POST", "/completion", data={
            "prompt": [300 + i] * 440,
            "id_slot": USER,
            "n_predict": 8,
            "ignore_eos": True,
            "stream": True,
            "return_progress": True,
        }):
            if "prompt_progress" in last and thread.ident is None:
                thread.start()
        thread.join()
        assert "error" not in last
        assert last["timings"]["predicted_n"] == 8
        # both prompts fit, only the old cells do not, so there is no reason to stop this request
        assert background[0].status_code == 200
        assert background[0].body["timings"]["predicted_n"] == 4


# both requests start in the same round, the background slot still holds its last conversation
@needs_sigstop
def test_old_cells_of_a_started_slot_are_counted():
    global server
    server.n_batch = 32
    server.kv_pool_protect_slot = USER
    server.start()
    for i in range(10):
        assert complete(BACKGROUND, [100 + i] * 300, 4).status_code == 200
        background, user = complete_together([
            (BACKGROUND, [250 + i] * 20, 4),
            (USER, [400 + i] * 400, 8),
        ])
        assert user.status_code == 200
        assert user.body["timings"]["predicted_n"] == 8
        assert background.status_code == 200


# one request with two prompts: both start in the same round, in this order
# each goes to the slot that holds the same start, or else to the other one
def complete_same_round(prompts: list[list[int]], cache_prompt: bool = True):
    return server.make_request("POST", "/completion", data={
        "prompt": prompts,
        "n_predict": 4,
        "ignore_eos": True,
        "cache_prompt": cache_prompt,
    })


def stop_and_read_log() -> str:
    server.stop()  # writes the rest of the log
    assert server.log_path is not None
    with open(server.log_path, errors="replace") as f:
        return f.read()


# the guard clears the old cells of a request that did not start yet, but not what that request asked for:
# without `cache_prompt`, its prompt must not be written to disk
@pytest.mark.skipif(sys.platform != "linux", reason="needs the SSD KV tier")
@pytest.mark.parametrize("cache_prompt", [False, True])
def test_cleared_slot_keeps_its_prompt_off_the_disk(cache_prompt: bool, tmp_path):
    global server
    server.kv_pool_protect_slot = USER
    server.ssd_kv_dir = str(tmp_path / "ssd")
    server.ssd_kv_min_tokens = 16
    server.ssd_kv_spill_on_shutdown = True
    server.log_path = str(tmp_path / "server.log")
    server.start()
    assert complete(BACKGROUND, [100] * 300, 4, cache_prompt).status_code == 200
    res = complete_same_round([[100] * 90, [400] * 400], cache_prompt)
    assert res.status_code == 200
    assert [r["id_slot"] for r in res.body] == [BACKGROUND, USER]

    log = stop_and_read_log()
    assert log.count("clearing this busy slot") == 1
    saves = re.search(r"cold-spill tier closed \(saves=(\d+)", log)
    assert saves is not None
    # with `cache_prompt` they are written, so the test can tell the difference
    assert (int(saves.group(1)) > 0) == cache_prompt


# the protected slot keeps its old cells, its new prompt can start with the same tokens
def test_old_cells_of_the_protected_slot_are_not_cleared(tmp_path):
    global server
    server.kv_pool_protect_slot = USER
    server.log_path = str(tmp_path / "server.log")
    server.start()
    assert complete(USER, [100] * 300, 4).status_code == 200
    res = complete_same_round([[100] * 200 + [300], [200] * 250])
    assert res.status_code == 503

    log = stop_and_read_log()
    assert log.count("stopping this busy slot") == 1
    assert "clearing this busy slot" not in log


# the protected request survives also when it is the largest one
def test_protected_slot_is_the_largest():
    global server
    server.kv_pool_protect_slot = USER
    server.start()
    user, background = complete_both_prompts([100] * 300, 150, [200] * 20, 300)
    assert user.status_code == 200
    assert user.body["timings"]["predicted_n"] == 150
    assert background.status_code == 503


def complete_both_prompts(user_prompt: list[int], n_user: int, background_prompt: list[int], n_background: int):
    return parallel_function_calls([
        (complete, (USER, user_prompt, n_user)),
        (complete, (BACKGROUND, background_prompt, n_background)),
    ])


# the cells of the protected slot are taken last, also when it is idle
def test_idle_protected_slot_goes_last():
    global server
    server.n_slots = 3
    server.kv_pool_protect_slot = USER
    server.cache_ram = 0  # a slot that gives its cells back has to read its prompt again
    server.no_cache_idle_slots = True
    server.start()
    assert complete(USER, [100] * 150, 4).status_code == 200
    assert complete(BACKGROUND, [200] * 150, 4).status_code == 200
    res = complete(2, [300] * 20, 300)
    assert res.status_code == 200
    assert res.body["timings"]["predicted_n"] == 300

    res = complete(USER, [100] * 150 + [400], 4)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == 150
    res = complete(BACKGROUND, [200] * 150 + [400], 4)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == 0


# with more slots, the largest ones are stopped, and no more than needed
@needs_sigstop
def test_largest_background_slots_are_stopped():
    global server
    server.n_slots = 4
    server.kv_pool_protect_slot = USER
    server.start()
    user, medium, large, small = complete_together([
        (USER, [100] * 5, 300),
        (1, [200] * 40, 200),
        (2, [300] * 150, 200),
        (3, [400] * 20, 180),
    ])
    assert user.status_code == 200
    assert user.body["timings"]["predicted_n"] == 300
    assert medium.status_code == 503
    assert large.status_code == 503
    assert small.status_code == 200
    assert small.body["timings"]["predicted_n"] == 180


# the saved prompt of the protected slot needs its cells before the batch is built, or it is read again in full
@pytest.mark.parametrize("n_background_prompt,user_prompt,n_cached", [
    (230, [100] * 300 + [300] * 15, 300),  # the next turn
    (205, [100] * 270 + [300] * 5, 270),   # a shorter prompt, that fits, but the saved one does not
])
def test_saved_prompt_of_protected_slot_is_restored(n_background_prompt: int, user_prompt: list[int], n_cached: int):
    global server
    server.kv_pool_protect_slot = USER
    server.start()
    assert complete(USER, [100] * 300, 10).status_code == 200
    user, background = complete_during_background([200] * n_background_prompt, 250, user_prompt, 8)
    assert user.status_code == 200
    assert user.body["timings"]["predicted_n"] == 8
    assert user.body["timings"]["cache_n"] >= n_cached
    assert background["error"]["type"] == "unavailable_error"

    # and the stopped request was saved
    res = complete(BACKGROUND, [200] * n_background_prompt + [300], 4)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] >= n_background_prompt


# the stopped slot is saved first, and must not push the prompt that is about to be restored out of a full cache
def test_saving_the_stopped_slot_keeps_the_prompt_to_restore(tmp_path):
    global server
    server.kv_pool_protect_slot = USER
    server.cache_ram = 1
    server.log_path = str(tmp_path / "server.log")
    server.start()
    assert complete(USER, [100] * 300, 10).status_code == 200
    # the user prompt becomes the oldest of five entries: together they fill the cache, one more does not fit
    for i in range(4):
        assert complete(BACKGROUND, [400 + i] * 300, 10).status_code == 200
    user, background = complete_during_background([200] * 230, 250, [100] * 300 + [300] * 15, 8)
    assert background["error"]["type"] == "unavailable_error"
    assert user.status_code == 200
    assert user.body["timings"]["cache_n"] >= 300
    # the background prompt took the place of the restored one, nothing had to go
    server.stop()  # writes the rest of the log
    with open(server.log_path, errors="replace") as f:
        assert "removing the cheapest entry" not in f.read()


# parent and child use the same cells for the prompt
def test_shared_prompt_of_parallel_completions_is_counted_once():
    global server
    server.n_slots = 3
    server.kv_pool_protect_slot = USER
    server.start()

    events = []
    user = []

    def complete_two():
        user.append(server.make_request("POST", "/completion", data={
            "prompt": [100] * 180,
            "id_slot": USER,
            "n_cmpl": 2,
            "n_predict": 20,
            "ignore_eos": True,
        }))

    thread = threading.Thread(target=complete_two)
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": [200] * 130,
        "id_slot": 2,
        "n_predict": 100,
        "ignore_eos": True,
        "stream": True,
    }):
        events.append(data)
        if len(events) == 3:
            thread.start()
    thread.join()
    assert user[0].status_code == 200
    assert "error" not in events[-1]
    assert events[-1]["timings"]["predicted_n"] == 100


@pytest.mark.parametrize("id_slot,kv_unified,expected", [
    (USER, True, "KV pool guard: protecting slot 0"),
    (7, True, "--kv-pool-protect-slot 7 is ignored: there are only 2 slots"),
    (USER, False, "--kv-pool-protect-slot 0 is ignored: the KV cache is not unified"),
    (None, True, None),
])
def test_startup_log_tells_if_the_guard_is_active(id_slot: int | None, kv_unified: bool, expected: str | None, tmp_path):
    global server
    server.kv_pool_protect_slot = id_slot
    server.kv_unified = kv_unified
    server.log_path = str(tmp_path / "server.log")
    server.start()
    server.stop()  # writes the rest of the log
    with open(server.log_path, errors="replace") as f:
        log = f.read()
    if expected is None:
        assert "KV pool guard" not in log and "kv-pool-protect-slot" not in log.split("system_info")[-1]
    else:
        assert expected in log


@pytest.mark.parametrize("cache_ram,expected", [(100, "saved in the prompt cache"), (0, "dropped")])
def test_log_tells_if_the_stopped_prompt_is_saved(cache_ram: int, expected: str, tmp_path):
    global server
    server.kv_pool_protect_slot = USER
    server.cache_ram = cache_ram
    server.log_path = str(tmp_path / "server.log")
    server.start()
    user, background = complete_both(300, 300)
    assert user.status_code == 200
    assert background.status_code == 503
    server.stop()  # writes the rest of the log
    with open(server.log_path, errors="replace") as f:
        lines = [line for line in f if "KV pool guard: freed" in line]
    assert len(lines) == 1
    assert expected in lines[0]
