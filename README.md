# forge

A small, policy-first coding agent in Go. One static binary, no third-party dependencies.

forge speaks the [Anthropic Messages API](https://docs.claude.com/en/api/messages) (`/v1/messages`). It works with:

- **Anthropic directly**: `https://api.anthropic.com` with a Console API key
- **LiteLLM**: any LiteLLM proxy that exposes the Anthropic-compatible `/v1/messages` endpoint, with a virtual key

You switch between them with **profiles**. A profile sets the backend, the model aliases, and how much the agent is allowed to do on its own, so the same binary can run fully autonomous in one setup and locked down in another.

## Quick start

```sh
go build -o forge .
./forge init                          # writes an example config to ~/.config/forge/config.json
export FORGE_ANTHROPIC_KEY=sk-ant-…
./forge doctor                        # checks every profile, everything
./forge run "explain this repo"
./forge chat -C ~/src/project
```

Chat commands: `/model <alias>`, `/usage`, `/clear`, `/exit`.

> Tip: forge reads its key from `FORGE_ANTHROPIC_KEY` instead of `ANTHROPIC_API_KEY`, so it won't change how other Anthropic tools on your machine authenticate.

## forge doctor

Just run `forge doctor`. It checks every profile in your config with every check. Use `forge doctor -p <name>` to check one profile.

A profile whose key isn't set is skipped (e.g. your LiteLLM key isn't set on your home machine). Asking for it with `-p` makes that a failure. The exit code is non-zero if any required check fails.

| Group | Checks |
|---|---|
| setup | key env var set, audit dir writable, `sh` or allowlisted commands on PATH, default model is a known alias |
| backend (required) | every model alias answers; token usage is reported (budgets depend on it); full tool round trip (`tool_use` → `tool_result` → answer); prompt caching (required when the profile enables it, informational otherwise) |
| features (report only) | streaming (SSE), extended thinking and whether thinking signatures survive a tool round trip, token counting, model list, image input, server-side web search |

Failures come with hints: wrong auth mode, LiteLLM endpoint not enabled, unknown model name, out of credit, unreachable host. A full run makes a few dozen tiny requests, typically well under a cent, plus one billed web search per profile.

## Example profiles

`forge init` writes two examples you can edit or delete:

| | `anthropic` | `litellm` |
|---|---|---|
| Backend | api.anthropic.com, `x-api-key` | your LiteLLM proxy, `Authorization: Bearer` |
| Commands | full shell, each command approved | no shell; only allowlisted command prefixes |
| File edits | auto | approved with a diff |
| `-yes` auto-approve | allowed | refused |
| Prompt caching | on | off until `forge doctor -cache` confirms it |

The provider and the policy are independent: you can run either backend with either level of autonomy.

## Safety model

| Control | Where |
|---|---|
| Only the configured `base_url` host is reachable; redirects are refused | `internal/llm` |
| All paths stay inside the workspace root (symlinks resolved); no writes inside `.git` | `internal/tools/workspace.go` |
| `shell: off` removes `run_command` entirely; `allowlist` runs with no shell, rejects metacharacters, and prefix-matches; `full` uses `sh -c` | `internal/tools/tools.go` |
| Commands never see API keys (allowlist mode gets a minimal env; full mode has every configured key env var removed) | `internal/tools/tools.go` |
| Per-tool `allow` / `ask` / `deny`. Denied tools are never offered to the model; tools that change things default to `ask` | profile `permissions` |
| `-yes` only works if the profile sets `allow_auto_approve` | `main.go` |
| `max_steps` and `token_budget` stop runaway loops | profile |
| JSONL audit log of every prompt, tool call, approval and token count (file mode 0600) | `~/.local/state/forge/` |

Allowlist entries are trust boundaries: `go test` runs the repo's own code, and some git subcommands take options that write files. Keep allowlists tight.

## Config reference

| Field | Meaning |
|---|---|
| `base_url` | API root (https; http only for localhost) |
| `api_key_env` | env var holding the key |
| `auth` | `x-api-key` (Anthropic) or `bearer` (LiteLLM) |
| `models` | alias → model ID, e.g. `fast`, `standard`, `strong` |
| `default_model` | alias used when `-m` isn't given |
| `prompt_caching` | add cache breakpoints (system, tools, latest turn) |
| `shell`, `shell_allowlist`, `command_timeout_seconds` | command execution policy |
| `permissions` | tool → `allow` / `ask` / `deny` |
| `allow_auto_approve`, `max_steps`, `token_budget` | autonomy limits |
| `audit_dir` | where audit logs go |
| `prices` | optional USD per million tokens per model, for cost estimates |

Project rules are read from `FORGE.md`, falling back to `CLAUDE.md` or `AGENTS.md`.

## Layout

```
main.go             CLI: init, profiles, doctor, run, chat
internal/llm        Messages API client (retries, auth modes, host guard)
internal/config     profiles and validation
internal/tools      workspace sandbox, tools, diff
internal/agent      agent loop, permissions, caching, budget, audit
```

The API client is a single `Create` call, so you can swap in the official [`anthropic-sdk-go`](https://github.com/anthropics/anthropic-sdk-go) if you prefer.

## Roadmap

- Streaming output
- Automatic model escalation (fast → standard → strong) after failed test runs
- Session save/resume and context compaction
- MCP client
- Parallel workers in git worktrees
- TUI and an embedded web dashboard

## License

MIT, see [LICENSE](LICENSE).
