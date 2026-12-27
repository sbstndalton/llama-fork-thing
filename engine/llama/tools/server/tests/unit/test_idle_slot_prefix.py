import re
import threading
import time
import pytest
from utils import *

# a request that asks for a slot by id, while its conversation is in another idle slot

server = ServerPreset.tinyllama2()

CHAT = [100] * 200


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 512
    server.n_slots = 2
    server.n_predict = -1
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 100
    server.kv_unified = True
    server.log_path = str(tmp_path / "server.log")


def complete(id_slot: int, prompt: list[int], n_predict: int = 4, cache_prompt: bool = True):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "n_predict": n_predict,
        "ignore_eos": True,
        "cache_prompt": cache_prompt,
        "return_tokens": True,
    })
    assert res.status_code == 200
    assert res.body["id_slot"] == id_slot or id_slot == -1
    return res.body


# both slots are busy at the same time, so none of them is saved when the other one starts, and both end idle
def fill_both(prompt_0: list[int], prompt_1: list[int]):
    first = []
    thread = threading.Thread(target=lambda: first.append(complete(1, prompt_1)))
    n = 0
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": prompt_0, "id_slot": 0, "n_predict": 120, "ignore_eos": True, "stream": True,
    }):
        assert "error" not in data
        n += 1
        if n == 2:
            thread.start()
    thread.join()
    assert len(first) == 1


def log() -> str:
    server.stop()
    with open(server.log_path, errors="replace") as f:
        return f.read()


@pytest.mark.parametrize("unified", [True, False])
def test_conversation_moves_to_the_requested_slot(unified: bool):
    global server
    server.kv_unified = unified
    if not unified:
        server.n_ctx = 1024
    server.start()
    first = complete(1, CHAT)
    prompt = CHAT + first["tokens"] + [300] * 5
    moved = complete(0, prompt)
    assert moved["timings"]["cache_n"] >= len(CHAT)
    # and the next turn stays there
    again = complete(0, prompt + moved["tokens"] + [301])
    assert again["timings"]["cache_n"] >= len(prompt)
    # same answer as without any cache
    server.stop()
    server.start()
    fresh = complete(0, prompt, cache_prompt=False)
    assert fresh["timings"]["cache_n"] == 0
    assert fresh["tokens"] == moved["tokens"]


# as seen live: the requested slot holds another conversation, which must not get lost either
def test_both_conversations_survive_the_swap():
    global server
    server.start()
    other = [200] * 60
    fill_both(other, CHAT)
    assert complete(0, CHAT + [300])["timings"]["cache_n"] >= len(CHAT)
    assert complete(0, other + [300])["timings"]["cache_n"] >= len(other)
    assert complete(1, CHAT + [301])["timings"]["cache_n"] >= len(CHAT)


# the requested slot has a shorter start of the same prompt, so its own state alone gives no reason to look further
def test_longer_start_in_the_other_slot_wins():
    global server
    server.start()
    fill_both([100] * 150 + [200] * 2, CHAT)
    # 150 of 272 tokens are the same in slot 0
    assert complete(0, CHAT + [300])["timings"]["cache_n"] >= len(CHAT)


# the best start is in the requested slot: nothing is moved
def test_better_requested_slot_is_kept():
    global server
    server.start()
    fill_both([200] * 10, CHAT)
    assert complete(1, CHAT + [300])["timings"]["cache_n"] >= len(CHAT)
    assert "holds a better start of the prompt" not in log()


# a busy slot is not touched
def test_busy_slot_is_left_alone():
    global server
    server.start()
    done = []
    thread = threading.Thread(target=lambda: done.append(complete(0, CHAT + [300])))
    n = 0
    last = {}
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": CHAT, "id_slot": 1, "n_predict": 80, "ignore_eos": True, "stream": True,
    }):
        assert "error" not in data
        last = data
        n += 1
        if n == 2:
            thread.start()
    thread.join()
    assert last["timings"]["predicted_n"] == 80
    assert len(done) == 1
    assert "holds a better start of the prompt" not in log()


# a request that does not reuse prompts must not move anything
def test_request_without_cache_moves_nothing():
    global server
    server.start()
    complete(1, CHAT)
    assert complete(0, CHAT + [300], cache_prompt=False)["timings"]["cache_n"] == 0
    assert "holds a better start of the prompt" not in log()


# the options that turn the saving off still do
@pytest.mark.parametrize("off", ["cache_ram", "idle_slots"])
def test_off_as_before(off: str):
    global server
    if off == "cache_ram":
        server.cache_ram = 0
    else:
        server.no_cache_idle_slots = True
    server.start()
    complete(1, CHAT)
    assert complete(0, CHAT + [300])["timings"]["cache_n"] == 0
    assert "holds a better start of the prompt" not in log()


# the cache is full: older prompts go, not the one that the request needs
def test_full_cache_keeps_the_needed_prompt():
    global server
    server.cache_ram = 1
    server.start()
    for i in range(6):
        complete(0, [400 + i] * 300)
    fill_both([200] * 60, CHAT)
    assert complete(0, CHAT + [300])["timings"]["cache_n"] >= len(CHAT)


# next to the pool guard, in both directions
@pytest.mark.parametrize("id_from", [0, 1])
def test_with_protected_slot(id_from: int):
    global server
    server.kv_pool_protect_slot = 0
    server.start()
    complete(id_from, [100] * 300)
    # the same prompt twice does not fit into the pool of 512 cells
    assert complete(1 - id_from, [100] * 300 + [300])["timings"]["cache_n"] >= 300


# the slot still holds a long prompt that is saved first, and the small one that the request needs would be the first to go
def test_saving_the_old_prompt_keeps_the_needed_one():
    global server
    server.cache_ram = 1
    server.start()
    small = [100] * 250
    complete(0, small)
    for i in range(4):
        complete(0, [400 + i] * 300, 10)
    complete(0, [350] * 400)
    assert complete(0, small + [300])["timings"]["cache_n"] >= len(small)


# a second conversation with the same start gets that start, and the first one keeps its own prompt
@pytest.mark.parametrize("saved", [False, True])
def test_fork_leaves_the_first_conversation_alone(saved: bool):
    global server
    server.start()
    complete(1, CHAT)
    if saved:
        complete(1, [400] * 60)
    assert complete(0, CHAT[:120] + [300] * 60)["timings"]["cache_n"] >= 119
    assert complete(1, CHAT + [301])["timings"]["cache_n"] >= len(CHAT)
    assert "the cached prompt is kept" in log()


# the next turn without the last few tokens is the same conversation: no second copy
def test_short_rest_is_not_kept():
    global server
    server.start()
    complete(1, CHAT, 10)
    assert complete(0, CHAT + [300] * 5)["timings"]["cache_n"] >= len(CHAT) - 1
    assert "the cached prompt is kept" not in log()


# the end of every answer is not sent back (left out thinking), and the conversation changes its slot every time
def test_copies_of_one_conversation_do_not_pile_up():
    global server
    server.n_ctx = 1024
    server.debug = True
    server.start()
    chat = [100 + i for i in range(200)]
    for i in range(6):
        res = complete(i % 2, chat, 60)
        if i > 0:
            assert res["timings"]["cache_n"] >= 199
        chat += [310 + i] * 5
    states = re.findall(r"cache state: (\d+) prompts", (text := log()))
    assert text.count("the cached prompt is kept") >= 4
    assert int(states[-1]) <= 2


# an entry from before sleeping must not outrank all the new ones
def test_age_survives_sleeping():
    global server
    server.cache_ram = 1
    server.sleep_keep_cache = True
    server.sleep_idle_seconds = 2
    server.start()
    for i in range(30):
        complete(0, [330 + i] * 300)
    for _ in range(100):
        if server.make_request("GET", "/props").body["is_sleeping"]:
            break
        time.sleep(0.1)
    else:
        assert False, "the server does not sleep"
    # takes one of them out: there is room, so the next prompts are saved without dropping any
    complete(0, [359] * 300 + [301])
    complete(0, CHAT + [101] * 100)
    for i in range(3):
        complete(0, [400 + i] * 300)
    assert complete(0, CHAT + [101] * 100 + [300])["timings"]["cache_n"] >= 300
