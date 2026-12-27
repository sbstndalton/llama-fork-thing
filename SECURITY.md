# Security Policy

## Reporting a vulnerability

Please report security issues privately using **GitHub Security Advisories** ("Report a vulnerability" under the Security tab of this repository). Do not open public issues for unpatched security bugs.

## Deployment notes

- **Bind to localhost by default:** `llama-server` has no built-in user authentication beyond an optional `--api-key`. Bind `--host 127.0.0.1` and place it behind your own authenticated reverse proxy.
- **Optional SSD KV spill (`--ssd-kv-dir`):** This feature is OFF by default. If you enable it, serialized KV tensors are written **unencrypted** on disk — only point `--ssd-kv-dir` at an encrypted filesystem (e.g. LUKS/dm-crypt). Requests carrying `X-No-Prompt-Persist: 1` (or `"no_persist": true` in JSON) opt out of disk persistence.
- **Untrusted GGUF files and chat templates:** Treat third-party model files and custom Jinja templates as untrusted input and run the server under an unprivileged account.
