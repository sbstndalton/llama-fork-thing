# Engram graft (`LLAMA_ENGRAM_GRAFT`)

Experimental, off by default, for NemoChonk only. DeepSeek-V4.1 has a lookup memory: the last 2 to 4 tokens are hashed to
24 rows of a large frozen table. A small trained adapter can read such rows into another model. This is the llama.cpp side
of the adapter format `bline-engram-graft-v1`
([adapter and reference code](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3), Apache-2.0).
The code here is our own; it uses ggml operations every backend already runs for this model.

For each token: the last 256 bytes of the text are tokenized with the donor's tokenizer, the last 4 donor tokens give 24
rows of 256 values (`e`), and before layer 1

```
n = rms_norm(e)*norm_e        k = W_key n        v = W_val n
g = sigmoid(<rms_norm(h)*norm_h, rms_norm(k)*norm_k>/sqrt(n_embd) + bias)     closed below tau
h = h + alpha*gamma*g*v       h: hyper-connection stream 2, the others stay as they are
```

## Use

```bash
# donor tokenizer (tokenizer.json and config.json of the donor, no weights)
python3 convert_hf_to_gguf.py DONOR_DIR --vocab-only --outfile donor-vocab.gguf
# hash constants: make-engram-json.py from the adapter page writes engram-L1.json
python3 convert_engram_graft_to_gguf.py --adapter adapter.safetensors --manifest engram-L1.json \
    --donor-vocab donor-vocab.gguf --table TABLE.safetensors --outfile graft.gguf

LLAMA_ENGRAM_GRAFT=graft.gguf llama-server -m nemochonk.gguf ...
```

| Variable | |
|---|---|
| `LLAMA_ENGRAM_GRAFT` | the switch: path of the graft file. Not set: no file is opened, no operation is added |
| `LLAMA_ENGRAM_GRAFT_ALPHA` | strength, default 1. 0 adds no operation |
| `LLAMA_ENGRAM_GRAFT_TABLE` | another path for the table |
| `LLAMA_ENGRAM_GRAFT_SHUFFLE=1` | control: always a wrong row of the same head |
| `LLAMA_ENGRAM_GRAFT_BLINE=1` | the rules of the authors' server instead of their PyTorch reference, see below |

A graft file that does not fit stops the start with a reason. A read error later means no lookup for that token.

## The two published versions differ

| | PyTorch reference (default here) | B-Line server |
|---|---|---|
| gate | `g` if `g >= tau`, else 0 | `max(0, g - tau)` |
| token that ends inside a character | repeats the lookup of the text so far | no lookup |
| broken bytes | become U+FFFD | dropped, no lookup |
| the donor's special tokens written in the text | one token | ordinary text |

With tau 0.705 an open gate is 0.705 to 1 in the first and 0 to 0.295 in the second, so the added vector is much smaller.
Which one the adapter was trained for has to be tested. Both start a new text at a control token.

## Limits

- The table is read from the file for every token (24 rows), the page cache is the only cache.
- Saved chats store the token of each cell while the switch is on. The automatic caches (`--cache-disk` and the SSD cache) keep
  chats of different graft files, tables and settings apart by their key; without the graft the keys are as before.
- Files saved by hand (`--slot-save-path`) have no such key: do not load them with another setting. Between two settings that
  are both on this is not noticed.
- `--fit` does not count the adapter (about 80 MiB).
- Not on Windows.

## Check

`tests/test-engram-graft` tests the text window. `tests/engram-graft/check.py` compares hash, rows, gate and result with the
reference, on made-up data: 1,000 tokens at the real width, and inside a tiny NemoChonk with the text fed in one piece, in
small pieces, token by token, beside a second chat, and after a saved chat is restored.
