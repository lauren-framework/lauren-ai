# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.8.1] - 2026-11-30

### Fixed

- The Anthropic transport no longer crashes on an Anthropic-compatible provider that omits
  or nulls a field Anthropic itself always sends. `AnthropicTransport` streamed through
  `client.messages.stream()`, whose helper folds every event into a running message
  snapshot that the transport never reads. On a stream without `usage`, or whose text or
  thinking block starts as `null`, that snapshot code raised `AttributeError` or
  `TypeError` (`'NoneType' object has no attribute 'output_tokens'`, `unsupported operand
  type(s) for +=: 'NoneType' and 'str'`) inside the SDK, and every turn failed
  identically. The transport now reads the raw event stream, `create(stream=True)`, and
  handles the same events as before.
- A `null` token count in a streamed `message_delta` or a plain response now reports `0`
  instead of leaking `None` into `TokenUsage`.

## [1.8.0] - 2026-11-30

### Added — OpenAI Responses transport (`provider="openai_responses"`)

- `LLMConfig(provider="openai_responses", ...)` and
  `LLMConfig.for_openai_responses(...)` talk to `POST /v1/responses` through the
  OpenAI SDK's `responses` resource, with `OpenAIResponsesTransport` implementing
  the same `Transport` protocol as every other provider: `complete` (streaming and
  non-streaming), `count_tokens` (an estimate) and `embed` (raises
  `NotImplementedError`: the Responses API has no embeddings). `system` becomes
  `instructions`, tool calls and results become `function_call` and
  `function_call_output` items matched by call id, `max_tokens` becomes
  `max_output_tokens`, and the whole history is resent on every call (no
  `previous_response_id`, so `store=False` works). Stream events map to
  `CompletionChunk`s: text, `ToolCallDelta`s keyed by call id, reasoning summaries
  as `reasoning_content_delta`, and `response.completed` / `response.incomplete`
  to the usage and stop reason. A stream that ends without either raises
  `TransientTransportError`.
- `ResponsesOptions` (`LLMConfig.responses_options`) adjusts the mechanics for a
  service that accepts only part of the API: `store`, `stream_only` (always
  stream; a non-streaming `complete()` assembles the stream), `omit` (top-level
  fields that are never sent) and `request_transform` (sees the finished request
  body last). They are generic hooks and encode no service's policy. Fields the
  installed SDK's `responses.create` has no parameter for travel in `extra_body`.
- `ApiKeyProvider` works for the new provider with the same per-request
  resolution and the same `openai>=1.106.0` guard as `provider="openai"`: two
  requests carry two different tokens. `LLMConfig` only widens its check (a
  callable `api_key` is now also accepted for `openai_responses`).
- Exception classification is shared with `OpenAITransport`
  (`_classify_openai_exception`), so both map SDK errors identically; the
  `provider` on the error is `"openai_responses"`. A failure reported inside a
  stream (`response.failed`, an `error` event, or an SDK `APIError` raised for
  `{"error": ...}` data) is classified by its code and keeps it on `__cause__`.
- `LLMModule` reports `supports_responses` capabilities for the provider and
  registers the native `OpenAIClient` and `OpenAIResponsesService` (not the
  Realtime service).
- Requires `openai>=1.97.2`. The Responses API is in the SDK from 1.66.0, but
  releases before 1.97.2 do not decode the stream's `error` event (the SDK yields
  an untyped `ResponseAudioDeltaEvent`), which would hide the service's error code.
  An older SDK raises `AgentConfigError`. The floor comes from running the new
  contract tests over every 1.x release from 1.66.0. `nox -s tests_openai_sdk` and
  CI now also run 1.97.2 and 1.106.0 (the first release with a callable `api_key`).
- Stop sequences are not sent (the Responses API has none; one warning per
  transport). `reasoning_content` is not replayed. Nothing in this change was run
  against the live OpenAI API: the tests use hand-built fixtures in the shapes of
  the SDK's own `openai.types.responses` models, decoded by the real SDK in
  `tests/unit/test_openai_responses_sdk_contract.py`.
- No existing provider changes behaviour. `OpenAITransport._classify_exception`
  now delegates to the shared function with identical results.

## [Earlier, not yet rolled up (1.2.0 to 1.7.0)]

These entries were left under `[Unreleased]` while 1.2.0 to 1.7.0 shipped, and are kept
as written. Each is already in a published release.

### Added — an `api_key` that is asked for before every request (OpenAI)

- `LLMConfig.api_key` accepts an `ApiKeyProvider` for `provider="openai"`: a
  callable, sync or async, that returns the key and is called before every
  request, streaming included. Use it for credentials that expire, such as an
  OAuth access token, without rebuilding the client. `ApiKeyProvider` is
  exported from `lauren_ai`. A string key behaves exactly as before.
- The provider's own exception reaches the caller unchanged and no request is
  sent; a provider returning anything but a non-empty `str` raises `TypeError`.
- It requires `openai>=1.106.0`. Earlier releases accept a callable and send its
  `repr` as the bearer token, so Lauren raises `AgentConfigError` there instead
  of building the client. The declared `openai>=1.35` floor is unchanged,
  because string keys still work on it.
- A callable `api_key` for `anthropic`, `ollama` or `litellm` raises `ValueError`
  when the config is created.
- CI runs the unit suite on four `openai` SDK lines (`nox -s tests_openai_sdk`):
  the 1.35 floor, and the newest 1.x, 2.x and 3.x.

### Fixed — Anthropic SDK 1.x and 2.x support

- `AnthropicTransport` failed on every ordinary request with `anthropic` 1.x
  and 2.x: it always passed `temperature` to `messages.create` / `messages.stream`,
  and SDK 1.0 removed `temperature`, `top_p` and `top_k` from those methods
  (`TypeError: ... got an unexpected keyword argument 'temperature'`). Only
  thinking requests and `count_tokens` worked.
- The transport now adapts to what the installed SDK and API version accept.
  `temperature=1.0`, the API default, is omitted. A non-default value goes
  through `extra_body` on SDK 1.x (API version `2023-06-01`). SDK 2.x sends API
  version `2026-10-21`, which rejects these parameters with HTTP 400 even at
  their default, so Lauren does not send them there and logs one warning per
  parameter. Pinning `default_headers={"anthropic-version": "2023-06-01"}`
  restores forwarding. SDK 0.x behaviour is unchanged.
- This also keeps Lauren's own `temperature=0.0` summarisation calls working on
  SDK 2.x, where the HTTP 400 would otherwise only have been logged and the
  summary skipped.
- Added `tests/unit/test_anthropic_sdk_contract.py`, which drives the real SDK
  against a mock HTTP server, and a `tests_anthropic_sdk` nox session and CI job
  that run the unit suite on the newest 0.x, 1.x and 2.x releases. The lockfile
  pins one SDK version, which is how this went unnoticed.
- Documented the differences, including that SDK 1.x requires an `httpx2` client
  for `client_options={"http_client": ...}`, in the provider SDK compatibility
  guide.

### Improved — Incremental conversation history accounting

- `ShortTermMemory` now caches per-message character and token estimates and
  incrementally tracks tool-call/result history as messages are appended.
- Replaced or repaired histories invalidate and rebuild the indexes, preserving
  full-validation fallback behavior for rewritten or malformed exchanges.
- Context-fitting and compaction gates reuse the cached message-token total
  rather than re-estimating the complete conversation each time.

### Fixed — OpenAI-compatible `reasoning_content` round-trip

- OpenAI-compatible non-streaming and streaming responses now preserve the
  provider's exact `reasoning_content` separately from visible assistant text.
- Assistant memory, snapshots, journals, compaction, retries, cassettes, and
  session resume retain the field on the same tool-call message.
- OpenAI-compatible serialization replays the field verbatim; Anthropic and
  other provider serializers do not emit it. Missing-reasoning HTTP 400s stay
  non-retryable and receive a payload-free recovery hint.

### Added — Transaction-safe tool-call conversations

- Added provider-neutral `ToolExchange` memory transactions and strict history
  validation shared by `run()` and `run_stream()`.
- Parallel, denied, filtered, cancelled, and partially completed tool batches
  now commit one result per requested call, synthesizing bounded interruption
  errors for unresolved calls and preserving provider call order.
- OpenAI-compatible and Anthropic serializers fail locally on malformed tool
  history instead of silently dropping result blocks. New lifecycle signals
  expose exchange start, per-result, commit, abort, repair, and invariant
  violation states without payload logging.

### Added — ToolMeta & ToolContext extensions

Four new decoration-time fields on `ToolMeta` and three new runtime fields on
`ToolContext` / `ToolCallContext`, giving function-form tools structured access
to per-call seeded state, per-run persistent state, singleton dependencies, and
per-call injected extras.

**New `@tool()` / `ToolMeta` fields (immutable, set at decoration time):**

- **`label: str`** — Pretty display name for TUI, logs, and `describe()`.
  `ToolMeta.display_label` property returns `label` when set, otherwise
  title-cases `name` (`"read_file"` → `"Read File"`).

- **`initial_state: Callable[[], dict[str, object]] | None`** — Zero-arg
  factory called before **every tool invocation** to produce a fresh
  `ctx.state` seed.  The returned dict is shallow-merged into `ctx.state`
  before dispatch, so callers can guarantee keys are present without defensive
  `setdefault` calls.  `None` → `ctx.state` starts empty as before.

- **`initial_tool_state: Callable[[], dict[str, object]] | None`** — Zero-arg
  factory called **once at `run()` / `run_stream()` start** per tool name.
  The returned dict becomes `ctx.tool_state` for the entire run; the same
  dict object is handed to every call within that run so mutations accumulate.
  `None` → `ctx.tool_state` starts as `{}`.

- **`dependency_factory: Callable[[], dict[str, object]] | None`** — Zero-arg
  factory called **once at run start** per tool name.  Result exposed as
  `ctx.dependencies`.  Use for expensive singletons (HTTP clients, DB pools)
  that should be constructed once and reused.  `None` → `ctx.dependencies`
  is `{}`.

**New `ToolContext` / `ToolCallContext` fields:**

- **`tool_state: dict[str, object]`** — Per-run, per-tool-name mutable dict.
  Same object for every call to this tool within one `run()`.  Seeded from
  `initial_tool_state()`.

- **`dependencies: dict[str, object]`** — Per-run singleton deps resolved from
  `dependency_factory()`.  Same object for every call.  Treat as read-only.

- **`extras: dict[str, object]`** — Per-call context injected by the runner.
  Fresh on each invocation.

**Removed from `ToolContext` / `ToolCallContext`:**

- **`request`** and **`execution_context`** — Removed.  Both are accessible
  via `ctx.agent_context.request` and `ctx.agent_context.execution_context`.
  Removing them eliminates the redundant two-source-of-truth and decouples the
  tool system from the lauren HTTP layer.

### Fixed — Memory trim user-anchor guard (prevents assistant-leading histories)

- **`ShortTermMemory.messages()`** and **`trim_to_fit()`** now stop trimming
  when dropping the next oldest turn would remove the last *conversational*
  user message, leaving a history that starts with an assistant or tool-result
  message.  All providers require the first non-system message to have
  `role:"user"`.  The previous floor guard (PRD-118) only prevented an
  *empty* message list; it did not prevent an *assistant-leading* list.

  The failure scenario: user sends `"please fix the docs"`, agent makes 3
  parallel tool calls including `list_directory(recursive=True)`, the
  consolidated results exceed the 128 KB token budget.  The trim loop dropped
  the small original user intent (20 chars), leaving
  `[assistant_3_tools, user_results]` — which Anthropic rejected with
  `400: messages: at least one message is required`.

- **`_is_conversational_user(message)`** — new helper that distinguishes a
  real user turn from a `role:"user"` tool-result response.  A message whose
  content is entirely `tool_result` blocks cannot open a conversation; all
  other user messages can.  The guard fires only when no conversational user
  message would remain after the drop.

### Fixed — Streaming tool-use atomicity: closed the full cancellation window

Three bugs were fixed together (prd-streaming-tool-use-atomicity):

**Bug 1 — Cancellation window between `add_assistant` and the inner `try:`**

`_stream_loop` called `memory.add_assistant()` at line 1159, then had four
`await` calls (ModelCallComplete, on_turn_complete hook, AgentTurnComplete,
budget check) before the inner `try: ... except BaseException: ensure_valid()`
block at line 1216.  A `GeneratorExit`, `CancelledError`, or
`AgentBudgetExceededError` raised at any of those awaits left memory with an
orphaned `assistant([tool_use])` and no matching `tool_result`.  Fix: moved
`memory.add_assistant()` inside the `try:` block so `ensure_valid()` is
guaranteed to fire on any exception or cancellation after the assistant message
is committed.

**Bug 2 — `ensure_valid()` not called before each `memory.messages()`**

`ShortTermMemory.messages()` returns a healed snapshot but does not persist
the heal into `self._messages`.  The next `add_user()` call (from the
following `run_stream()` invocation) appended to the unhealed `_messages`,
potentially accumulating inconsistency across turns.  Fix: `ensure_valid()`
is now called at the top of every `_stream_loop` iteration, immediately before
`memory.messages()`, to persist heals into `_messages` before further
mutations.

**Bug 3 — `MockTransport._completion_as_stream` never emitted `tool_call_delta` chunks**

`_stream_loop` builds `accumulated_tool_calls` exclusively from
`chunk.tool_call_delta`.  The previous `_completion_as_stream` only emitted
a text chunk and a stop-reason chunk — no `tool_call_delta` — so every test
using `queue_tool_use()` + `stream=True` silently produced
`accumulated_tool_calls=[]` and never triggered tool execution.  Fix:
`_completion_as_stream` now emits one `CompletionChunk(tool_call_delta=...)`
per tool call with the full input JSON as `input_delta`.

### Fixed — Real parallel tool results now consolidated into one message

- **`ShortTermMemory.add_tool_results(results)`** — new batch method that adds
  all results for a parallel tool-call turn as **one** `role:"user"` message
  with multiple `tool_result` content blocks.  `_stream_loop` now calls this
  instead of looping over `add_tool_result`.  Without this, 3 parallel tool
  calls produced 3 separate user messages; Anthropic checked only the
  immediately-following message, saw just the first result, and returned
  `400: tool_use ids found without tool_result blocks immediately after`
  even though all three tools had completed successfully.

### Fixed — Parallel tool_use healer now produces one consolidated message

- **`_heal_dangling_tail` / `_heal_dangling_tail_unconditional`** now produce
  a **single** `role:"user"` message containing **all** missing `tool_result`
  content blocks, instead of N separate messages (one per missing ID).
  Anthropic requires every `tool_use` in an assistant turn to have its
  `tool_result` in the *immediately following* user message.  When 7 parallel
  tool calls were interrupted before any results arrived, the previous healer
  inserted 7 separate user messages.  Anthropic saw the first one contained
  only one result, declared the other 6 missing, and returned
  `400: tool_use ids found without tool_result blocks immediately after`.

### Fixed — `ShortTermMemory` trim floor guard

- **`ShortTermMemory.messages()`** no longer returns an empty list when a
  single user message exceeds the token budget.  Previously the trim loop
  (`while snapshot and total_chars > budget_chars`) would drop the only
  remaining message, resulting in an empty `messages` list that caused
  Anthropic to return `400: messages: at least one message is required`.
  This happened in practice when agenthicc prepended large `@mention` file
  contents to the user intent (e.g. a 200 KB source file).  The fix adds a
  floor guard: the loop stops before dropping the last non-system turn,
  and the oversized message is sent as-is.

- **`ShortTermMemory.trim_to_fit()`** has the same floor guard applied.

- Both methods now emit a `UserWarning` when a single message cannot be
  trimmed to fit the token budget, so callers can detect the situation and
  consider truncating large payloads upstream.

### Fixed — Anthropic `tool_use` / `tool_result` conversation healing

- **`_heal_dangling_tail` / `_heal_dangling_tail_unconditional`** now produce
  canonical `role:"user"` / `{"type": "tool_result", "tool_use_id": ...}`
  synthetic messages instead of the previous OpenAI-only `role:"tool"` /
  `tool_call_id` format.  Anthropic rejected the old format with
  `400 — tool_use ids found without tool_result blocks immediately after`,
  which caused the phase loop to retry until exhaustion and show a misleading
  "exhausted N attempts" failure.

- **`_message_to_anthropic()`** now converts any legacy `role:"tool"` message
  (OpenAI-format synthetic result already persisted in memory from an older
  session) to a valid Anthropic `role:"user"` / `tool_result` content block,
  preventing the 400 on resuming sessions that were serialised before this fix.

- **`_stream_loop()`** (`_agents/_runner.py`) now wraps tool execution and
  `memory.add_tool_result()` in a `try/except BaseException` block that calls
  `memory.ensure_valid()` before re-raising.  This closes the corruption window
  that existed between `memory.add_assistant()` (tool_use committed) and
  `memory.add_tool_result()` (tool_result committed): a `GeneratorExit` or
  `CancelledError` from the caller no longer leaves an orphaned `tool_use` in
  the conversation history.



### Added — MCP integration

- **`AgentMcpServer`** (`lauren_ai.mcp.AgentMcpServer`) — wraps any `@agent`-decorated class
  as a first-class MCP server exposing `run`, `stream`, `memory` (resource), and
  `system_prompt` (prompt) endpoints.  Call `.build_module(llm_module)` to get a Lauren
  `@module` ready for `LaurenFactory.create()`.

- **`McpServerConfig`** (re-exported from `lauren_ai.mcp`) — pairs an alias string with an
  `McpClientProtocol` instance; pass a list to `AgentModule.for_root(mcp_servers=[...])`.

- **Dynamic MCP tool discovery** — `AgentModule.for_root` grows a `dynamic_mcp` flag;
  when enabled, a `_DynamicMcpBridge` singleton subscribes to
  `notifications/tools/list_changed` and atomically diffs the tool catalogue at runtime,
  adding and removing namespaced tools from every eligible agent's tool map.

- **`McpAgentTeam`** (`lauren_ai.mcp.McpAgentTeam`) — coordinates multiple independently
  deployed `AgentMcpServer` instances as a multi-agent team.  Accepts a `coordinator`
  `@agent` class and a dict of `alias → McpClientProtocol` workers; returns an
  `McpTeamResult` with the final answer and per-worker token usage.

- **`McpTeamResult`** and **`TeamWorkerResult`** — aggregated and per-worker result
  dataclasses returned by `McpAgentTeam.run()`.

- **`McpConversationStore`** (`lauren_ai.mcp.McpConversationStore`) — `ConversationStore`
  implementation backed by a remote MCP server via `resources/read` and `tools/call`;
  compatible with any MCP server that exposes `save_conversation` / `delete_conversation`.

- **`McpUserMemoryStore`** (`lauren_ai.mcp.McpUserMemoryStore`) — `UserMemoryStore`
  implementation backed by a remote MCP server; expects `save_user_fact`, `get_user_facts`,
  and `delete_user_fact` tools on the server.

- **`McpMemoryFact`** — dataclass returned by `McpUserMemoryStore.get_all()` representing
  a single stored user-memory key/value pair.

- **`McpPromptTemplate`** (`lauren_ai.mcp.McpPromptTemplate`) — adapter that wraps an MCP
  prompt as a callable prompt template; can be passed directly to `@agent(system=...)`.
  Implements `async __call__(**arguments)` and supports `Chain` composition via `|`.

- **`McpSystemPromptBuilder`** (`lauren_ai.mcp.McpSystemPromptBuilder`) — lazily fetches a
  named MCP prompt at agent startup and returns it as a plain `str` system prompt.

- **`list_mcp_prompts`** (`lauren_ai.mcp.list_mcp_prompts`) — convenience coroutine that
  lists all prompts on a connected client and returns a `McpPromptTemplate` per entry.

- **`McpResourceKnowledgeSource`** (`lauren_ai.mcp.McpResourceKnowledgeSource`) — bridges
  MCP resource listings into the lauren-ai knowledge-source duck-typed protocol; implements
  `async search(query, k)` returning `KnowledgeChunk` objects.

- **`KnowledgeChunk`** — dataclass representing a single retrieved knowledge fragment with
  `content`, `source`, `metadata`, and optional `score` fields.

- **`AgentSamplingHandler`** (`lauren_ai.mcp.AgentSamplingHandler`) — routes MCP
  `sampling/createMessage` requests to an `AgentRunnerBase`, allowing MCP server tools to
  leverage the host LLM for sub-tasks without managing their own credentials.

- **`@use_mcp_servers(*aliases)`** — class decorator that restricts which MCP server aliases
  an agent is allowed to call; stored as `AgentMeta.allowed_mcp_aliases` and enforced by the
  MCP bridge at tool-injection time.

### Added — Signals

- **`ToolProgressEvent`** (`lauren_ai.ToolProgressEvent`) — lifecycle signal emitted when an
  MCP tool sends a `notifications/progress` message; carries `tool_name`, `tool_use_id`,
  `progress`, `total`, `message`, and `alias`.

- **`McpToolsRefreshed`** (`lauren_ai.McpToolsRefreshed`) — lifecycle signal emitted by the
  dynamic MCP bridge after atomically updating the tool catalogue; carries `alias`, `added`,
  `removed`, and `total` counts.

- **`serialize(event)`** (`lauren_ai.serialize`) — converts any dataclass-based
  `LifecycleEvent` to a JSON-safe dict with a `signal_type` discriminator key; handles nested
  dataclasses, `type` values, enums, datetimes, and UUIDs.

- **`EventSink` protocol** (`lauren_ai.EventSink`) — runtime-checkable protocol for pluggable
  event sinks; implementations expose `async on_signal(signal)` and are called sequentially
  before the `SignalBus` fan-out.

### Added — HTTP endpoints

- **`AgentHttpModule`** (`lauren_ai._http.AgentHttpModule`) — factory that creates a Lauren
  `@module` with two standard HTTP endpoints for deploying any `@agent` as an HTTP service:
  `POST /chat` (JSON response) and `POST /stream` (NDJSON SSE streaming).

- **`AgentEvent`** union type and wire-serialisable event dataclasses — `AgentHttpTokenEvent`,
  `AgentToolStartEvent`, `AgentToolResultEvent`, `AgentToolProgressEvent`, and `AgentDoneEvent`
  each implement `to_json()` for SSE serialisation.

### Added — Unified tool context

- **`UnifiedToolContext`** (`lauren_ai._tools.UnifiedToolContext`) — runtime-checkable
  `Protocol` satisfied by both `ToolContext` and `McpToolContext`; allows tool functions to be
  registered as both native `@tool()` and `@mcp_tool()` without modification.

- **`ToolContextAdapter`** (`lauren_ai._tools.ToolContextAdapter`) — wraps an `McpToolContext`
  to present the `ToolContext`-compatible interface, including `agent_context`, `turn`,
  `session_id`, and MCP-specific pass-through methods like `report_progress` and `log`.

### Added — Python 3.15

- Python 3.15 is supported: it is in the package classifiers, in the noxfile's
  `SUPPORTED_PYTHONS`, and in the `unit` and `integration` CI matrices.

### Fixed — CI ran no tests on Python 3.11, 3.13 or 3.14

- The `unit` and `integration` jobs installed the matrix interpreter and then
  ran a nox session pinned to `PRIMARY_PYTHON` (3.12). On every other version
  nox could not find 3.12, skipped the session and exited 0, so those jobs
  passed without running a test. They now set `LAUREN_AI_PRIMARY_PYTHON` to the
  matrix interpreter, so each job tests on the version it names.
- A missing interpreter is now an error on CI (`CI` set) instead of a skipped
  session. Locally it is still a skip, so contributors can run only the Python
  versions they have installed.

## [1.1.0] - 2026-05-21

### Added

- **`@use_hooks(*hook_classes)` decorator** — attaches injectable ``ToolHook`` classes to a
  ``@tool()``.  Each hook class is a subclass of ``ToolHook`` and may override any combination
  of ``before_tool_call``, ``after_tool_call``, and ``on_tool_error``.  Multiple ``@use_hooks``
  on the same tool stack (merge) in order.  Hook classes are auto-decorated with
  ``@injectable(scope=SINGLETON)`` if not already marked.

- **``ToolHook`` base class** and decision return types — ``BeforeToolHookDecision`` (proceed /
  abort / modify), ``AfterToolHookDecision`` (proceed / replace), ``ErrorToolHookDecision``
  (reraise / suppress_with).  Unoverridden methods are no-ops (proceed / reraise).

- **``ToolCallContext``** — extends ``ToolContext`` with ``tool_name: str`` and
  ``tool_input: dict[str, Any]`` (mutated in place when a ``modify`` decision is returned).

- **``global_tool_hooks``** parameter on ``AgentModule.for_root()`` — registers hook classes
  that fire for every tool call in the module.  Global hook classes are resolved as DI singletons
  and passed to the runner's ``ToolExecutor`` as ``global_hooks``.

- **Hook execution order** (per call): global before → per-tool before → dispatch → per-tool
  after → global after.  Error hooks follow the same after order (per-tool first, then global).
  A ``before_tool_call`` returning ``abort`` short-circuits all remaining hooks and the tool
  itself.  An ``on_tool_error`` returning ``suppress_with`` swallows the exception and skips all
  remaining error hooks.

- Added maintainer-oriented development guides under `docs/development/`, covering setup, testing, versioning, changelog writing, and release workflows.

### Changed

- Simplified `AgentRunnerBase` construction: the runner no longer accepts `config=...`, so direct construction now uses `AgentRunnerBase(transport=..., signals=..., cache_backend=...)`.
- Moved model fallback into `AgentModule.for_root()`, so agents that omit `model=` now inherit the module's `LLMConfig.model` during wiring.
- Updated `AgentTestClient` and mock-runner helpers to assign `"mock-model"` when needed instead of building synthetic `LLMConfig` objects for tests.
- Changed the default `nox` session set to `lint`, `tests`, `format`, `build`, `build_check`, and `prek`; docs, typechecking, and other workflows remain available as explicit sessions.
- Clarified release automation around the new development docs and current GitHub Actions workflow.

### Removed

- Removed the local `[tool.uv.sources]` path override from `pyproject.toml`, so `lauren` is resolved like a normal dependency instead of via a repository-local source mapping.

### Fixed

- Fixed the failing nox/test helper path by updating runner construction and mock-model fallback logic to match the current `AgentRunnerBase` API.

[Unreleased]: https://github.com/lauren-framework/lauren-ai/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/lauren-framework/lauren-ai/releases/tag/v1.1.0
[1.0.0]: https://github.com/lauren-framework/lauren-ai/releases/tag/v1.0.0
