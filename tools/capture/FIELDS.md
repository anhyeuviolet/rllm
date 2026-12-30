# What `claude -p` really sends: the fields of its requests

Measured on 2026-12-17 with `claude` **2.1.351** on Windows, started as a script starts it for one job (`--bare --model
qwen4-35b-a3b --output-format json --permission-mode dontAsk --effort high --session-id … --max-turns 40 --allowedTools …
--disallowedTools … --tools Bash,Read[,Edit]`, the task on stdin) against a stand-in server on `127.0.0.1`. The raw recordings go to
`$RLLM_CAPTURES/<label>/server/` and are not in this repository. `samples/` has them with every text replaced (`system` too: the
format of its three blocks is below). The sample is **small**: short tasks, a few turns. Long histories, images and tools other than
Bash, Read and Edit were not seen.

Commands: `python run_claude.py --scenario <tool|multi|notool|loop|error400|error400a|error500|cut|compact|…> --mode ro|write --label <label>`;
`python summarize.py <server folder>`; `python scan.py`; `python sanitize.py` (makes `samples/` again).

## Paths and headers

| Item | Seen |
| --- | --- |
| Path | **Only** `POST /v1/messages?beta=true` (50 requests in 17 runs). The query is `beta=true` and nothing else. No `count_tokens`, no `/v1/models`, no `GET`. `stream` is always `true` |
| Authentication | `Authorization: Bearer <ANTHROPIC_AUTH_TOKEN>`. No `x-api-key` |
| Headers, in order | `Accept`, `Authorization`, `Content-Type`, `User-Agent`, `X-Claude-Code-Session-Id`, `X-Stainless-{Arch,Lang,OS,Package-Version,Retry-Count,Runtime,Runtime-Version,Timeout}`, `anthropic-beta`, `anthropic-dangerous-direct-browser-access`, `anthropic-version`, `x-app`, `Connection`, `Host`, `Accept-Encoding`, `Content-Length` |
| Fixed values | `anthropic-version: 2023-06-01`, `x-app: cli`, `X-Stainless-Timeout: 900`, `User-Agent: claude-cli/2.1.351 (external, sdk-cli)`, `Accept-Encoding: gzip, deflate, br, zstd`. The body is **not compressed** (no `Content-Encoding`) |
| Beta features | `anthropic-beta: claude-code-20250219,interleaved-thinking-2025-05-14,context-management-2025-06-27,thinking-token-count-2026-05-13,effort-2025-11-24` (the retry after a 400 has only `claude-code-…,interleaved-thinking-…,effort-…`) |
| `X-Claude-Code-Session-Id` | the same as `--session-id` and as `metadata.user_id.session_id`: it can group the requests of one job |
| Started inside a session of Claude Desktop | also `anthropic-client-platform` and `anthropic-client-version`; `User-Agent` becomes `… (external, claude-desktop, agent-sdk/0.3.347)`. A server **may meet both**: ignore unknown headers |

## The body: top fields

The order of the keys is fixed: `model, messages, system, tools, metadata, max_tokens, thinking, context_management, output_config, stream`.

| Field | Value seen | Note |
| --- | --- | --- |
| `model` | `qwen4-35b-a3b` | from `--model` |
| `messages` | a list of `{role, content}` | `role` is only `user` or `assistant`; no `system`, no `tool`. No other key in a message |
| `system` | **a list of 3 blocks** `{type:"text", text, [cache_control]}` | see below |
| `tools` | a list of `{name, description, input_schema}` | `Bash`, `Read` (read only) or `Bash`, `Edit`, `Read` (`--write`), sorted by name. A turn of `--resume … --tools ""` sends `tools: []` (the key is there, the list is empty). No `cache_control` on a tool. `input_schema` has `$schema` (draft 2020-12), `type`, `properties`, `required`, `additionalProperties: false`. The `description` of a tool is one short sentence (`Bash`: 22 characters, `Read`: 35) |
| `metadata` | `{user_id: "<JSON text>"}` | the JSON text `{"device_id":"<64 hex>","account_uuid":"","session_id":"<uuid>","cc_entrypoint":"sdk-cli"}`. Ignore it |
| `max_tokens` | `32000` | that of `CLAUDE_CODE_MAX_OUTPUT_TOKENS`, also in a turn of `--resume` |
| `thinking` | `{"type":"adaptive","display":"omitted"}` | **no** `budget_tokens`. The retry after a 400: `{"type":"adaptive"}` |
| `context_management` | `{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]}` | gone in the retry after a 400 |
| `output_config` | `{"effort":"high"}` | **this is the level of thinking.** `high` with `--effort high`, `medium` without `--effort` |
| `stream` | `true` | always |

**Never seen**: `temperature`, `top_p`, `top_k`, `stop_sequences`, `tool_choice`, `service_tier`, `betas`. The server chooses the sampling.

## `system`

Always **a list of 3 `text` blocks**, never a string:

| # | Content | `cache_control` |
| --- | --- | --- |
| 0 | `x-anthropic-billing-header: cc_version=2.1.351.<3 hex>; cc_entrypoint=sdk-cli;` | none |
| 1 | always `You are a Claude agent, built on Anthropic's Claude Agent SDK.` | `{"type":"ephemeral"}` |
| 2 | `CWD: <working folder>\nDate: <YYYY-MM-DD>` | `{"type":"ephemeral"}` |

**Block 0 changes from job to job**: its last 3 hex digits follow the first user message (the same task gives the same digits). Block 2
changes with the folder and the date. A prompt made straight from `system` therefore has another start for every job: **leave block 0 out**
(by its prefix `x-anthropic-billing-header:`) before looking for a shared prefix. The system part has only a few hundred characters because
of `--bare`: no CLAUDE.md, no long instructions for tools.

## `messages` and the kinds of blocks

- The first user message is **a list** `[{type:"text", text, cache_control}]` in turn 1 and **a string** from turn 2 on. The content is the
  same and the JSON is not: a server has to bring both to one form before it compares prefixes.
- Blocks seen: `text`, `thinking`, `tool_use`, `tool_result`. Not seen: `image`, `document`, `redacted_thinking`, `server_tool_use`, other roles.
- `assistant`: `thinking`, then `text`, then `tool_use`, in the order the server streamed them. Two `tool_use` of one turn are in **one** message.
- `tool_use`: `{type, id, name, input}`. `input` is what Claude Code made of it (`Edit` has a `"replace_all": false` that the server never
  sent). `id` is the one the server gave.
- **`thinking` comes back**: `{type:"thinking", thinking:"<the whole text>", signature:"<text>"}`. A signature comes back as it was; **without
  a `signature_delta` from the server it comes back as `"signature": ""`** (the block stays, no error). Every old assistant message has its
  `thinking`, so a long history carries all of it.
- `tool_result`: in a `user` message, **one block for each `tool_use`**, two results in one message. `content` was **a string** in all 19 cases.
  The order of the keys varies: `tool_use_id, type, content[, is_error]` or `type, content, is_error, tool_use_id`. `is_error` is `false` after
  a Bash that worked, **absent** after a Read that worked, `true` after an error (a missing file, a refused permission).
- Text after a `tool_result` in the **same** user message: what a script asks with `--resume`, the `system-reminder` after a cut stream, the
  request for a summary when the context fills. A server has to split that into the role `tool` and then the role `user`.
- `<system-reminder>…</system-reminder>` stands inside a `text` block of the user.

## `cache_control`

Only `{"type":"ephemeral"}` (no `ttl`). Places: blocks 1 and 2 of `system`, and **one** block at the end of the last message (the `text` in
turn 1, the last `tool_result` later, or the `text` after it). When the context fills it is on a `tool_use` of the assistant (6 times). Never on
`tools`, `thinking` or `system[0]`. At most 3 places in a request. It does not change the meaning of a prompt, and its place is no border of a
shared prefix.

## Errors, retries and cut streams: what the client does

| Case | What Claude Code does |
| --- | --- |
| The server answers 400 in the form of OpenAI `{"error":{message,type,param,code}}` | the same as with the form of Anthropic `{"type":"error","error":{type,message}}`: **3 requests in about 0.1 s**, two equal ones and a third **without** `context_management`, `thinking.display` and two betas. Then it ends with `is_error:true`, `terminal_reason: api_error`, `result: "API Error: 400 <error.message>"` |
| The server answers 500 | it tries **10 times or more**, further and further apart (0, 1, 3, 4, 10, 17, 34, 36, 39 s …). `X-Stainless-Retry-Count` stays `0`. With a server that keeps answering 500, `claude -p` lives for minutes |
| The stream ends before `message_stop` | 3 more tries (4 in all), each with **one more** `<system-reminder>` block ("Your response above was cut off mid-stream. Resume directly…") in the first user message; then the error `Connection lost mid-response` |
| The context fills | when `usage.input_tokens` comes near 200,000 (tried with 195,000) it adds a text of about 5,500 characters to the user message ("CRITICAL: Respond with TEXT ONLY…") and sends it with the same `tools`. The answer becomes the summary of a new request with a single user message. If `usage` stays that high it stops with `terminal_reason: rapid_refill_breaker`. So `usage.input_tokens` **has to be right** |
| `--max-turns` is reached | `subtype: error_max_turns`, `result: null`. A `--resume` sends the whole history again (`thinking` and signatures too) with `tools: []`, its prompt in the same message as the last `tool_result` |

## What a server should do

1. `/v1/messages?beta=true` is all that `claude -p --bare` needs: accept the query string.
2. **Do not answer 400 to an unknown field.** `context_management`, `output_config` and `thinking.display` are in the first request; a 400 costs
   two more requests.
3. `output_config.effort` was only `high` or `medium`; the command line takes other levels (`low`, `xhigh`, `max`), which were not tried.
   `thinking.type` is always `adaptive`: the server decides whether the model thinks.
4. A `thinking` answer is `content_block_start{type:"thinking",thinking:""}`, `thinking_delta` events, `signature_delta` (may be left out) and
   `content_block_stop`. `samples/resp-stream-tool.sse` is a stream that Claude Code took.
5. `tool_use` streams as `input_json_delta` (`partial_json`); a piece may end inside a string.
6. The stand-in sends all of `input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens` and `output_tokens` in `message_start` and
   `message_delta`. Leaving some out was **not tried**.

## Not checked

- Long histories, very large results of tools, images, more than 2 `tool_use` at once, a large `--max-turns`.
- `count_tokens` may be called in cases that were not run. The stand-in answers it, and answers without a stream, only to `selftest.py`.
- Other levels of `effort`; a `stop_reason` other than `end_turn` and `tool_use`; an `event: error` inside a stream; no `ping`.
- Other versions of `claude`, other systems: names of betas and fields may differ.
- Permissions are the business of the client, but: in the read-only mode `Bash(echo …)` **runs** though `echo` is not in `--allowedTools`; `touch`
  is refused with a `tool_result` of `is_error:true`. `Edit` makes a new file (an empty `old_string`) when the path of the folder is the long one,
  and is refused when it is the short form of Windows (`…\ABCDEF~1\…`).
