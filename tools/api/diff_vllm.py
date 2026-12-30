"""Ask two servers the same questions about their defaults and compare what clients see.

  NINFER_KEY=... python diff_vllm.py ask --url http://127.0.0.1:8082 --out vllm.json
  NINFER_KEY=... python diff_vllm.py ask --url http://127.0.0.1:18082 --out rllm.json
  python diff_vllm.py compare vllm.json rllm.json
  NINFER_KEY=... python diff_vllm.py both --vllm URL --rllm URL

Where both need the same card, the two are asked one after the other (`ask`, then `compare`). Standard
library only. These are the questions that the recorded replies do not answer; compare_replies.py replays the recorded ones.

Only facts are kept and compared: status, media type, the shape, type and field of an error, names of fields, how
the answer ended, which parts it has, tokens of the prompt, cached tokens, the kinds of events. Never a text.
`KNOWN` says where rllm differs and stays so, fact by fact: another fact of the same question, or another value, is
still a difference. Exit code: 0 no other difference, 1 there are some, 2 cannot compare.
"""
import argparse
import http.client
import json
import sys
from pathlib import Path

import client

MODEL = "qwen4-35b-a3b"
CHAT, TEXT, MESSAGES, COUNT, TOKENIZE = ("/v1/chat/completions", "/v1/completions", "/v1/messages",
                                         "/v1/messages/count_tokens", "/tokenize")
RESPONSES = "/v1/responses"
WAIT = 600                              # seconds for one answer
USER = [{"role": "user", "content": "Trả lời một từ: thủ đô Việt Nam?"}]
# More than two blocks of any prefix cache, the same in every run: its second reading may be cached.
LONG = [{"role": "user", "content": "".join(f"Kho số {i} còn {100 + i * 37 % 900} thùng sơn.\n" for i in range(1, 451))
         + "Kho số 137 còn bao nhiêu thùng sơn?"}]
SCHEMA = {"type": "object", "properties": {"ma_hang": {"type": "string"}}, "required": ["ma_hang"]}
TOOL = {"type": "function", "function": {"name": "tra_ton_kho", "description": "Tra tồn kho của một mã hàng", "parameters": SCHEMA}}
ANTHROPIC_TOOL = {"name": "tra_ton_kho", "description": "Tra tồn kho của một mã hàng", "input_schema": SCHEMA}
# As Codex offers them: a function, one in a namespace, and a web search that neither server has.
FLAT_TOOL = {"type": "function", "name": "tra_ton_kho", "description": "Tra tồn kho của một mã hàng", "strict": False, "parameters": SCHEMA}
FLAT_TOOLS = [FLAT_TOOL, {"type": "namespace", "name": "mcp__kho", "description": "Kho", "tools": [{**FLAT_TOOL, "name": "tim"}]},
              {"type": "web_search", "external_web_access": False}]
STOCK = [{"role": "user", "content": "Còn bao nhiêu thùng sơn mã ABC-200?"}]
INLINE = [*USER, {"role": "assistant", "content": "Hà Nội"}, {"role": "system", "content": "Từ giờ trả lời bằng tiếng Anh."}, *USER]


def questions(context=262144):
    """[(name, path, body, extra headers)]. A body of None is a GET, "HEAD" and "OPTIONS" are those methods. `context` is
    that of the server: three questions ask for more than it has."""
    chat = lambda **more: {"model": MODEL, "messages": USER, "max_tokens": 8, "temperature": 0, "reasoning_effort": "none", **more}
    text = lambda **more: {"model": MODEL, "prompt": "The capital of France is", "max_tokens": 4, "temperature": 0, **more}
    talk = lambda **more: {"model": MODEL, "messages": USER, "max_tokens": 8, "temperature": 0, "thinking": {"type": "disabled"}, **more}
    without = lambda body, *names: {k: v for k, v in body.items() if k not in names}
    out = []

    def ask(name, path, body=None, **headers):
        out.append((name, path, body, {k.replace("_", "-"): v for k, v in headers.items()}))
    ask("health", "/health")
    ask("health_head", "/health", "HEAD")
    ask("models", "/v1/models")
    ask("metrics", "/metrics")
    ask("version", "/version")
    ask("ping", "/ping")
    ask("not_found", "/v1/what")
    ask("wrong_method", CHAT)
    ask("browser", CHAT, "OPTIONS", Origin="http://localhost", Access_Control_Request_Method="POST")
    ask("detokenize", "/detokenize", {"model": MODEL, "tokens": [760, 6511]})
    # chat: what is missing, null, empty, or of another type
    ask("chat_plain", CHAT, chat())
    ask("chat_no_model", CHAT, without(chat(), "model"))
    ask("chat_empty_model", CHAT, chat(model=""))
    ask("chat_no_effort", CHAT, without(chat(), "reasoning_effort"))
    ask("chat_max_null", CHAT, chat(max_tokens=None))
    ask("chat_max_0", CHAT, chat(max_tokens=0))
    ask("chat_max_minus_1", CHAT, chat(max_tokens=-1))
    ask("chat_max_text", CHAT, chat(max_tokens="8"))
    ask("chat_max_float", CHAT, chat(max_tokens=8.0))
    ask("chat_both_max", CHAT, chat(max_tokens=8, max_completion_tokens=1))
    ask("chat_temperature_minus_1", CHAT, chat(temperature=-1))
    ask("chat_temperature_text", CHAT, chat(temperature="0"))
    ask("chat_top_p_0", CHAT, chat(temperature=1, top_p=0))
    ask("chat_top_k_minus_2", CHAT, chat(temperature=1, top_k=-2))
    ask("chat_min_p_2", CHAT, chat(temperature=1, min_p=2))
    ask("chat_seed_minus_1", CHAT, chat(temperature=1, seed=-1))
    ask("chat_seed_huge", CHAT, chat(seed=2**63))
    ask("chat_stop_5", CHAT, chat(stop=["1", "2", "3", "4", "5"]))
    ask("chat_stop_empty", CHAT, chat(stop=[""]))
    ask("chat_min_tokens", CHAT, chat(min_tokens=6, max_tokens=6))
    ask("chat_unknown_field", CHAT, chat(nobody_knows_this=1))
    ask("chat_no_role", CHAT, chat(messages=[{"content": "hi"}]))
    ask("chat_wrong_role", CHAT, chat(messages=[{"role": "robot", "content": "hi"}]))
    # chat: thinking
    ask("effort_inner_off", CHAT, without(chat(chat_template_kwargs={"reasoning_effort": "off"}), "reasoning_effort"))
    ask("effort_inner_none", CHAT, without(chat(chat_template_kwargs={"reasoning_effort": "none"}), "reasoning_effort"))
    ask("effort_against_enable", CHAT, chat(reasoning_effort="high", chat_template_kwargs={"enable_thinking": False}))
    ask("effort_against_thinking", CHAT, chat(reasoning_effort="high", chat_template_kwargs={"thinking": False}))
    ask("thinking_false", CHAT, without(chat(chat_template_kwargs={"thinking": False}), "reasoning_effort"))
    ask("thinking_budget", CHAT, chat(reasoning_effort="low", thinking_token_budget=4, max_tokens=16))
    ask("hide_reasoning", CHAT, chat(reasoning_effort="low", include_reasoning=False))
    # chat: streams
    ask("stream_plain", CHAT, chat(stream=True))
    ask("stream_options_no_stream", CHAT, chat(stream_options={}))
    ask("stream_options_empty", CHAT, chat(stream=True, stream_options={}))
    ask("stream_usage_each", CHAT, chat(stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True}))
    ask("stream_error", CHAT, chat(stream=True, max_tokens=0))
    # chat: tools and what shapes the answer
    ask("tools_none", CHAT, chat(messages=STOCK, tools=[TOOL], tool_choice="none", max_tokens=60))
    ask("tools_required", CHAT, chat(messages=STOCK, tools=[TOOL], tool_choice="required", max_tokens=60))
    ask("tools_named", CHAT, chat(messages=STOCK, tools=[TOOL], max_tokens=60,
                                  tool_choice={"type": "function", "function": {"name": "tra_ton_kho"}}))
    ask("tools_required_without", CHAT, chat(tool_choice="required"))
    ask("tools_one_call", CHAT, chat(messages=[{"role": "user", "content": "Còn bao nhiêu thùng sơn mã ABC-200 và ABC-300?"}],
                                     tools=[TOOL], parallel_tool_calls=False, max_tokens=200))
    # The old name of the reasoning in the history: the prompt is longer only if it is read.
    ask("chat_reasoning_content", CHAT, chat(messages=[*USER, {"role": "assistant", "content": "Hà Nội",
                                                              "reasoning_content": "Thủ đô là Hà Nội."}, *USER]))
    ask("json_object", CHAT, chat(response_format={"type": "json_object"}, max_tokens=60))
    ask("json_schema", CHAT, chat(response_format={"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}, max_tokens=60))
    # What the code of vLLM does not say.
    schema = lambda s, **more: chat(response_format={"type": "json_schema", "json_schema": {"name": "a", "schema": s}}, max_tokens=60, **more)
    ask("json_schema_overlapping_one_of", CHAT, schema({"oneOf": [{"type": "integer"}, {"type": "number"}]}))
    ask("json_schema_multiple_of", CHAT, schema({"type": "integer", "multipleOf": 5}))
    ask("json_schema_bad_ref", CHAT, schema({"$ref": "#/$defs/none"}))
    ask("json_schema_and_tools", CHAT, schema(SCHEMA, messages=STOCK, tools=[TOOL]))
    ask("json_schema_and_forced_tool", CHAT, schema(SCHEMA, messages=STOCK, tools=[TOOL], tool_choice="required"))
    ask("text_json_object", TEXT, text(response_format={"type": "json_object"}, max_tokens=60))
    ask("tools_named_unknown", CHAT, chat(tools=[TOOL], tool_choice={"type": "function", "function": {"name": "nobody"}}))
    ask("messages_tool_named", MESSAGES, talk(messages=STOCK, tools=[ANTHROPIC_TOOL], tool_choice={"type": "tool", "name": "tra_ton_kho"},
                                              max_tokens=60))
    ask("n_2", CHAT, chat(n=2))
    ask("logprobs", CHAT, chat(logprobs=True, top_logprobs=1))
    ask("presence_penalty", CHAT, chat(presence_penalty=0.5))
    ask("repetition_penalty", CHAT, chat(repetition_penalty=1.1))
    # The other fields, their ends, and what is out of them.
    ask("n_2_drawn", CHAT, chat(n=2, temperature=1, seed=1))
    ask("n_2_stream", CHAT, chat(n=2, temperature=1, seed=1, stream=True, stream_options={"include_usage": True}))
    ask("n_0", CHAT, chat(n=0, temperature=1))
    ask("n_5", CHAT, chat(n=5, temperature=1, seed=1))
    ask("text_n_2", TEXT, text(n=2, temperature=1, seed=1))
    ask("text_best_of_2", TEXT, text(best_of=2, temperature=1, seed=1))
    ask("logprobs_20", CHAT, chat(logprobs=True, top_logprobs=20))
    ask("logprobs_21", CHAT, chat(logprobs=True, top_logprobs=21))
    ask("logprobs_drawn_only", CHAT, chat(logprobs=True))
    ask("top_logprobs_alone", CHAT, chat(top_logprobs=2))
    ask("logprobs_stream", CHAT, chat(logprobs=True, top_logprobs=1, stream=True))
    ask("logprobs_thinking", CHAT, chat(logprobs=True, top_logprobs=1, reasoning_effort="low"))
    ask("logprobs_tools", CHAT, chat(messages=STOCK, tools=[TOOL], tool_choice="required", logprobs=True, top_logprobs=1, max_tokens=60))
    ask("text_logprobs", TEXT, text(logprobs=1))
    ask("text_logprobs_0", TEXT, text(logprobs=0))
    ask("text_logprobs_false", TEXT, text(logprobs=False))
    ask("frequency_penalty", CHAT, chat(frequency_penalty=0.5))
    ask("presence_penalty_3", CHAT, chat(presence_penalty=3))
    ask("repetition_penalty_0", CHAT, chat(repetition_penalty=0))
    ask("thinking_budget_0", CHAT, chat(reasoning_effort="low", thinking_token_budget=0, max_tokens=16))
    ask("thinking_budget_minus_2", CHAT, chat(reasoning_effort="low", thinking_token_budget=-2))
    # completions
    ask("text_no_max", TEXT, without(text(ignore_eos=True), "max_tokens"))
    ask("text_batch", TEXT, text(prompt=["a", "b"]))
    ask("text_empty", TEXT, text(prompt=""))
    ask("text_wrong_id", TEXT, text(prompt=[10**6]))
    ask("text_echo", TEXT, text(echo=True))
    ask("text_too_long", TEXT, text(prompt=[760] * context))
    # What the model does after its document has ended, with vLLM's number for that end in stop_reason.
    ask("text_document_end", TEXT, text(prompt="1 + 1 = 2.\n\nThe end.", max_tokens=2000))
    # messages
    ask("messages_plain", MESSAGES, talk())
    ask("messages_no_model", MESSAGES, without(talk(), "model"))
    ask("messages_max_0", MESSAGES, talk(max_tokens=0))
    ask("messages_max_too_long", MESSAGES, talk(max_tokens=context + 37856))
    ask("messages_budget", MESSAGES, talk(thinking={"type": "enabled", "budget_tokens": 1024}, max_tokens=1100))
    ask("messages_disabled_with_effort", MESSAGES, talk(output_config={"effort": "high"}))
    ask("messages_budget_small", MESSAGES, talk(thinking={"type": "enabled", "budget_tokens": 10}))
    ask("messages_budget_over_max", MESSAGES, talk(thinking={"type": "enabled", "budget_tokens": 1024}))
    ask("messages_budget_missing", MESSAGES, talk(thinking={"type": "enabled"}))
    ask("messages_tool_any", MESSAGES, talk(messages=STOCK, tools=[ANTHROPIC_TOOL], tool_choice={"type": "any"}, max_tokens=60))
    ask("messages_tool_reference", MESSAGES, talk(tools=[ANTHROPIC_TOOL], messages=[
        *STOCK, {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "tra_ton_kho", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [{"type": "tool_reference", "tool_name": "tra_ton_kho"}]}]}]))
    ask("messages_stop_5", MESSAGES, talk(stop_sequences=["1", "2", "3", "4", "5"]))
    # An inline system message stays where it is, or goes to the front: the counts of the prompt tell.
    ask("count_inline_system", COUNT, {"model": MODEL, "messages": INLINE})
    ask("count_first_system", COUNT, {"model": MODEL, "messages": [m for m in INLINE if m["role"] != "system"],
                                      "system": "Từ giờ trả lời bằng tiếng Anh."})
    # responses. The counts of the prompt tell how items, tools and reasoning are read.
    say = lambda **more: {"model": MODEL, "input": "hi", "max_output_tokens": 8, "temperature": 0, "reasoning": {"effort": "none"}, **more}
    thought = {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "Phải tra kho."}]}
    called = [*STOCK, thought, {"type": "function_call", "call_id": "a", "name": "tra_ton_kho", "arguments": "{\"ma_hang\": \"ABC-200\"}"},
              {"type": "function_call", "call_id": "b", "name": "tim", "namespace": "mcp__kho", "arguments": "{}"},
              {"type": "function_call_output", "call_id": "a", "output": "417"},
              {"type": "function_call_output", "call_id": "b", "output": [{"type": "input_text", "text": "một "}, {"type": "input_text", "text": "hai"}]}]
    ask("responses", RESPONSES, say())
    ask("responses_stream", RESPONSES, say(stream=True))
    ask("responses_thinking", RESPONSES, say(reasoning={"summary": "auto"}, include=["reasoning.encrypted_content"], stream=True))
    ask("responses_effort_medium", RESPONSES, say(reasoning={"effort": "medium"}))
    ask("responses_effort_minimal", RESPONSES, say(reasoning={"effort": "minimal"}))
    ask("responses_tools", RESPONSES, say(input=STOCK, tools=FLAT_TOOLS, max_output_tokens=60))
    ask("responses_tools_stream", RESPONSES, say(input=STOCK, tools=FLAT_TOOLS, max_output_tokens=60, stream=True))
    ask("responses_history", RESPONSES, say(input=called, tools=FLAT_TOOLS, instructions="Trả lời ngắn."))
    # An output that answers no call, as Codex keeps goals; text between two calls; a tool that says nothing of itself.
    ask("responses_lone_output", RESPONSES, say(input=[*USER, {"type": "function_call_output", "name": "goal", "output": "Trả lời ngắn."}]))
    ask("responses_text_between", RESPONSES, say(tools=FLAT_TOOLS, input=[*called[:3], {"role": "assistant", "content": "Tìm tiếp."}, *called[3:]]))
    ask("responses_bare_tool", RESPONSES, say(tools=[{"type": "function", "name": "f"}]))
    ask("responses_unfinished", RESPONSES, say(input=[*USER, {**thought, "status": "incomplete"}]))
    ask("responses_developer", RESPONSES, say(input=[{"role": "developer", "content": "Trả lời ngắn."}, *USER]))
    ask("responses_store", RESPONSES, say(store=True))
    ask("responses_max_0", RESPONSES, say(max_output_tokens=0))
    ask("responses_no_input", RESPONSES, without(say(), "input"))
    ask("responses_previous", RESPONSES, say(previous_response_id="resp_not_there"))
    ask("responses_background", RESPONSES, say(background=True, store=True))
    ask("responses_required", RESPONSES, say(input=STOCK, tools=[FLAT_TOOL], tool_choice="required", max_output_tokens=60))
    ask("responses_json", RESPONSES, say(text={"format": {"type": "json_object"}}, max_output_tokens=60))
    ask("responses_schema", RESPONSES, say(text={"format": {"type": "json_schema", "name": "a", "strict": True, "schema": {
        "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}}}, max_output_tokens=60))
    # By its own name, which only one namespace has.
    ask("responses_named", RESPONSES, say(input=STOCK, tools=FLAT_TOOLS, tool_choice={"type": "function", "name": "tim"}, max_output_tokens=60))
    ask("responses_logprobs", RESPONSES, say(include=["message.output_text.logprobs"]))
    ask("responses_logprobs_stream", RESPONSES, say(include=["message.output_text.logprobs"], top_logprobs=2, stream=True))
    ask("responses_top_logprobs_alone", RESPONSES, say(top_logprobs=2))
    ask("responses_penalties", RESPONSES, say(presence_penalty=0.5, frequency_penalty=0.5, repetition_penalty=1.1))
    ask("responses_budget", RESPONSES, say(reasoning={"effort": "high"}, thinking_token_budget=3, max_output_tokens=60))
    ask("responses_custom_tool", RESPONSES, say(tools=[{"type": "custom", "name": "ve", "description": "Vẽ"}]))
    ask("responses_file_search", RESPONSES, say(tools=[{"type": "file_search", "vector_store_ids": ["a"]}]))
    ask("responses_foreign_reasoning", RESPONSES, say(input=[*USER, {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAAAB"}, *USER]))
    ask("responses_too_long", RESPONSES, say(input="7 " * (context + 37856)))
    # tokenize, bodies that are none, keys
    ask("tokenize", TOKENIZE, {"model": MODEL, "prompt": "Hà Nội", "return_token_strs": True})
    ask("tokenize_chat", TOKENIZE, {"model": MODEL, "messages": USER})
    ask("body_text", CHAT, b"{}", Content_Type="text/plain")
    ask("body_list", CHAT, b"[]")
    ask("body_not_utf8", CHAT, b'{"model": "\xff"}')
    ask("key_wrong", CHAT, chat(), Authorization="Bearer wrong")
    ask("key_wrong_tokenize", TOKENIZE, {"model": MODEL, "prompt": "a"}, Authorization="Bearer wrong")
    ask("key_wrong_metrics", "/metrics", None, Authorization="Bearer wrong")
    # The second reading may come from the cache: what the usage then says.
    for i in (1, 2):
        ask(f"cache_chat_{i}", CHAT, chat(messages=LONG))
    ask("cache_messages", MESSAGES, talk(messages=LONG))
    ask("cache_stream", CHAT, chat(messages=LONG, stream=True, stream_options={"include_usage": True}))
    return out


MISSING = "(missing)"                   # a fact that only the other side has
ERROR = ("error", "error_type", "error_param")


def refused(param, kind="BadRequestError"):
    """rllm says 400 and names `param`, where vLLM answers."""
    return {"status": (200, 400), "error": (MISSING, "openai"), "error_type": (MISSING, kind), "error_param": (MISSING, param)}


def taken(param):
    """rllm answers where the schema of vLLM says 400 and names `param`."""
    return {"status": (400, 200), "error": ("openai", MISSING), "error_type": ("Bad Request", MISSING), "error_param": (param, MISSING)}


def no_route(**more):
    return {"status": (200, 404), "error": (MISSING, "openai"), "error_type": (MISSING, "Not Found"), "error_param": (MISSING, None), **more}


def fuller(kind, param=None):
    """The same status, and an error in the form of OpenAI where vLLM has none."""
    return {"error": ("none", "openai"), "error_type": (MISSING, kind), "error_param": (MISSING, param)}


def cut(*parts):
    """The events of a chat stream whose finish_reason comes in a chunk of its own here, and with the last text in vLLM."""
    return {"events": (["role", "content", *parts], ["role", "content", "empty", *parts])}


# Where rllm differs from vLLM and why that stays: {question: (why, {fact: (vLLM, rllm)})}.
# Only these values are known. Of `fields` and `names` it is what only one side has, name by name; a function says
# which names. Where the two known statuses differ, one side answers and the other refuses: what only one of them has
# follows from that, but the error itself has to be here. A difference that is not here is new.
NOT_BUILT = "refused with 400 that names the field: not built"
PARAM = "the same 400, and `param` names another place"
OPTIONAL = "names that may be missing in the types of OpenAI, and that the code of vLLM leaves at null"
PHASE, CALL = "output[].phase", ("output[].async", "output[].caller")
STREAM_PHASE = {"fields": (["item.phase", "response." + PHASE], [])}
READ = {"vllm:kv_cache_usage_perc", "vllm:num_preemptions_total", "vllm:num_requests_running", "vllm:num_requests_waiting"}
METRICS = ("rllm has the names that clients read, not all of vLLM; neither asks for the key", {"names": (lambda name: name not in READ, [])})
CACHE = "rllm keeps prefixes in blocks of 2048 tokens and vLLM in smaller ones"
TOOL_CALLS = ["choices[].message.tool_calls" + name for name in ("", "[].function", "[].function.arguments", "[].function.name", "[].id", "[].type")]
KNOWN = {
    # what is not built, or taken on purpose
    "n_5": ("at most as many answers as the engine runs at once (--sessions, 4): more get a 400", refused(None)),
    "text_logprobs_false": ("taken here as none, and vLLM reads it as 0: the logprobs of the drawn tokens",
                            {"fields": (["choices[].logprobs." + k for k in ("text_offset", "token_logprobs", "tokens", "top_logprobs")], [])}),
    "text_best_of_2": (NOT_BUILT, refused("best_of")),
    "text_batch": (NOT_BUILT, refused("body.prompt", "Bad Request")),
    "text_echo": (NOT_BUILT, refused("echo")),
    "hide_reasoning": (NOT_BUILT, refused("include_reasoning")),
    "stream_usage_each": (NOT_BUILT, {**refused("stream_options"), "media": ("text/event-stream", "application/json")}),
    "json_schema_and_tools": ("a call or the JSON here, and in vLLM only the JSON unless a tool is `strict`",
                              {"fields": ([], TOOL_CALLS), "finish": ("stop", "tool_calls"), "parts": (["content"], ["tool_calls"]),
                               "completion_tokens": (14, 37)}),
    "tools_one_call": ("the answer ends with the one call that is allowed, and vLLM draws the end of the turn after it", {"completion_tokens": (37, 36)}),
    "messages_no_model": ("rllm takes a request without a model", taken("body.model")),
    "messages_budget_over_max": ("a budget that max_tokens ends first is taken here, a 400 of vLLM", taken("body")),
    "messages_budget_missing": ("thinking without a budget is taken here, a 400 of vLLM", taken("body.thinking.enabled.budget_tokens")),
    "responses_custom_tool": (NOT_BUILT, refused("tools.0")),
    "responses_top_logprobs_alone": ("a 400 here, and vLLM drops top_logprobs without a word where include does not ask for the logprobs",
                                     refused("top_logprobs")),
    "responses_file_search": ("a hosted tool is refused by its name here, and vLLM leaves it out without a word", refused("tools.0")),
    "responses_previous": ("nothing is kept here: 400, where vLLM looks for it and says 404",
                           {"status": (404, 400), "error_type": ("invalid_request_error", "BadRequestError"),
                            "error_param": ("response_id", "previous_response_id")}),
    # other paths and methods
    "health": ("the body says what the second card does, and vLLM has none",
               {"media": (None, "application/json"), "body": ("empty", MISSING), "fields": (MISSING, ["front"])}),
    "health_head": ("HEAD is answered as GET, and vLLM has only GET", {"status": (405, 200)}),
    "metrics": METRICS, "key_wrong_metrics": METRICS,
    "detokenize": ("no /detokenize here", no_route()),
    "version": ("no /version here", no_route()),
    "ping": ("no /ping here", no_route(media=(None, "application/json"))),
    "browser": ("a browser of another origin is let in by neither: 405 here, and vLLM has no origin that it allows",
                {"status": (400, 405), "media": ("text/plain", "application/json"), "body": ("text", MISSING), "error": (MISSING, "openai"),
                 "error_type": (MISSING, "Method Not Allowed"), "error_param": (MISSING, None)}),
    "key_wrong_tokenize": ("/tokenize asks for the key here, and vLLM only under /v1", {"status": (200, 401), "error": (MISSING, "plain")}),
    # the form of an error whose status is the same
    "not_found": ("the 404 has the form of OpenAI here", fuller("Not Found")),
    "wrong_method": ("the 405 has the form of OpenAI here", fuller("Method Not Allowed")),
    "body_not_utf8": ("the 400 has the form of OpenAI here", fuller("Bad Request", "body")),
    "chat_max_minus_1": (PARAM, {"error_type": ("BadRequestError", "Bad Request"), "error_param": ("max_tokens", "body.max_tokens")}),
    "chat_top_k_minus_2": (PARAM, {"error_type": ("BadRequestError", "Bad Request"), "error_param": (None, "body.top_k")}),
    "chat_no_role": (PARAM, {"error_type": ("Bad Request", "BadRequestError"),
                             "error_param": ("body.messages.0.ChatCompletionDeveloperMessageParam.role", None)}),
    "chat_temperature_minus_1": (PARAM, {"error_param": ("temperature", None)}),
    "chat_top_p_0": (PARAM, {"error_param": ("top_p", None)}),
    "json_schema_multiple_of": (PARAM, {"error_param": (None, "response_format")}),
    "json_schema_bad_ref": (PARAM, {"error_param": (None, "response_format")}),
    "text_wrong_id": (PARAM, {"error_param": (None, "prompt")}),
    "text_too_long": (PARAM, {"error_param": ("max_tokens", "input_tokens")}),
    "messages_budget_small": (PARAM, {"error_param": ("body.thinking.enabled.budget_tokens", "body.thinking.budget_tokens")}),
    "responses_max_0": (PARAM, {"error_param": ("max_tokens", "max_output_tokens")}),
    "responses_unfinished": ("both refuse to go on with an unfinished item, and `param` names the item here",
                             {"error_param": ("continue_final_message", "input.1")}),
    "responses_background": ("nothing is kept here: the 400 has another type", {"error_type": ("invalid_request_error", "BadRequestError")}),
    "responses_foreign_reasoning": ("the 400 names the item, and vLLM names input", {"error_param": ("input", "input.1.encrypted_content")}),
    "responses_too_long": ("the 400 names input and has the code of OpenAI, which Codex knows", {"error_param": ("input_tokens", "input")}),
    # names of the items of /v1/responses
    **{"responses" + name: (OPTIONAL, {"fields": ([PHASE], [])}) for name in (
        "", "_history", "_lone_output", "_text_between", "_bare_tool", "_developer", "_store", "_json", "_schema", "_logprobs", "_penalties", "_budget")},
    "responses_stream": (OPTIONAL, STREAM_PHASE), "responses_logprobs_stream": (OPTIONAL, STREAM_PHASE),
    "responses_tools": (OPTIONAL, {"fields": (CALL, [])}), "responses_named": (OPTIONAL, {"fields": (CALL, [])}),
    "responses_tools_stream": (OPTIONAL, {"fields": (["item.async", "item.caller", *("response." + name for name in CALL)], [])}),
    "responses_required": (OPTIONAL, {"fields": ([*CALL, "output[].namespace"], [])}),
    # how a stream is cut
    **{name: ("the finish_reason comes in a chunk with an empty delta, as vLLM too sends it after a call", events) for name, events in (
        ("stream_plain", cut("[DONE]")), ("stream_options_empty", cut("[DONE]")), ("logprobs_stream", cut("[DONE]")),
        ("n_2_stream", {"events": (["role", "content", "usage", "[DONE]"], ["role", "content", "empty", "content", "empty", "usage", "[DONE]"])}))},
    # what the cache of prefixes says
    "cache_chat_1": ("created_cache_tokens is always 0 here", {"cache_made": (6528, 0)}),
    "cache_chat_2": (CACHE, {"cached": (6528, 6144)}), "cache_messages": (CACHE, {"cached": (6528, 6144)}),
    "cache_stream": (CACHE, {"cached": (6528, 6144)}),
}


def paths(value, at=""):
    """Names of all fields, however deep. Elements of a list are one place."""
    if isinstance(value, dict):
        if at.endswith("logprobs.top_logprobs[].") and "token" not in value:
            return                      # of a completion: its names are the texts of tokens
        for name, inner in value.items():
            yield f"{at}{name}"
            yield from paths(inner, f"{at}{name}.")
    elif isinstance(value, list):
        for inner in value:
            yield from paths(inner, f"{at[:-1]}[]." if at else "[].")


def error_facts(body):
    error = body.get("error")
    if isinstance(error, dict):
        form = "anthropic" if body.get("type") == "error" else "openai"
        return {"error": form, "error_type": error.get("type"), "error_param": error.get("param")}
    return {"error": "plain" if error is not None else "none"}


# Of the answer object of /v1/responses: what only one side has or what repeats the request, so nothing that a client goes
# on. (vLLM: `ResponsesResponse` in entrypoints/openai/responses/protocol.py, main 0e94d32.)
ONE_SIDE = {"input_messages", "output_messages", "kv_transfer_params", "ec_transfer_params", "presence_penalty", "frequency_penalty", "error",
            "store", "max_tool_calls", "prompt", "prompt_cache_key", "prompt_cache_options", "prompt_cache_retention", "safety_identifier",
            "service_tier", "top_logprobs", "user", "usage.input_tokens_details.input_tokens_per_turn",
            "usage.input_tokens_details.cached_tokens_per_turn", "usage.output_tokens_details.tool_output_tokens",
            "usage.output_tokens_details.output_tokens_per_turn", "usage.output_tokens_details.tool_output_tokens_per_turn"}


def without_one_side(fields):
    bare = lambda name: name.removeprefix("response.")
    return [f for f in fields if bare(f) not in ONE_SIDE and not bare(f).startswith(("tools[].", "reasoning.", "text.", "metadata."))]


def usage_facts(usage):
    if not isinstance(usage, dict):
        return {}
    if "input_tokens_details" in usage:
        details = usage["input_tokens_details"] or {}
        return {"prompt_tokens": usage.get("input_tokens"), "completion_tokens": usage.get("output_tokens"),
                "cached": details.get("cached_tokens"), "cache_made": details.get("cache_write_tokens")}
    if "input_tokens" in usage:
        read, made = (usage.get(f"cache_{k}_input_tokens") for k in ("read", "creation"))
        return {"prompt_tokens": usage["input_tokens"] + (read or 0) + (made or 0), "cached": read, "cache_made": made,
                "completion_tokens": usage.get("output_tokens")}
    details = usage.get("prompt_tokens_details") or {}
    return {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached": details.get("cached_tokens"), "cache_made": details.get("created_cache_tokens")}


def whole_facts(body):
    """Of an answer that came in one piece."""
    facts = {"fields": sorted(set(paths({k: v for k, v in body.items() if k not in ("tokens", "token_strs")})))}
    facts.update(usage_facts(body.get("usage")))
    for name in ("count", "input_tokens", "max_model_len"):
        if name in body:
            facts[name] = body[name]
    if body.get("choices"):
        choice = body["choices"][0]
        message = choice.get("message") or {}
        facts.update(choices=len(body["choices"]), finish=choice.get("finish_reason"), stop_reason=choice.get("stop_reason"),
                     parts=[k for k in ("reasoning", "content", "tool_calls") if message.get(k)])
    elif body.get("object") == "response":
        facts.update(fields=without_one_side(facts["fields"]), finish=body.get("status"), parts=[i.get("type") for i in body.get("output", [])])
    elif body.get("type") == "message":
        facts.update(finish=body.get("stop_reason"), parts=[b.get("type") for b in body.get("content", [])])
    return facts


def stream_facts(text):
    """Of a stream: the fields of all its chunks, the usage, the end, and the kinds of its events without repeats."""
    kinds, fields, facts, usages = [], set(), {}, 0
    for event, data in client.sse_blocks(text):
        if data == "[DONE]":
            kinds.append(data)
            continue
        chunk = json.loads(data)
        fields.update(paths(chunk))
        if "error" in chunk:
            facts.update(error_facts(chunk))
        # The last event of /v1/responses has the whole answer, and only there is its usage.
        whole = chunk.get("response") if isinstance(chunk.get("response"), dict) else {}
        if whole.get("usage"):
            facts.update(finish=whole.get("status"), parts=[i.get("type") for i in whole.get("output", [])])
        if usage := chunk.get("usage") or whole.get("usage"):
            usages += 1
            facts.update(usage_facts(usage))
        kind = event or ""
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            kind = "+".join(k for k in ("role", "reasoning", "content", "tool_calls") if delta.get(k)) or "empty"
            if choice.get("finish_reason"):
                facts.update(finish=choice["finish_reason"], stop_reason=choice.get("stop_reason"))
        if chunk.get("choices") == []:
            kind = "usage"
        if not kinds or kinds[-1] != kind:
            kinds.append(kind)
    # The first chunk that ends the answer may carry text or not: how the tokens were cut decides that.
    if any(kind.startswith("response.") for kind in kinds):
        fields = without_one_side(fields)
    return {**facts, "fields": sorted(fields), "events": kinds, "usages": "one" if usages == 1 else "none" if not usages else "many"}


def facts_of(path, status, kind, text):
    """What of a reply is compared."""
    facts = {"status": status, "media": client.media(kind)}
    if path == "/metrics":
        names = {line.split("{")[0].split(" ")[0] for line in text.splitlines() if line and line[0] != "#"}
        return {**facts, "names": sorted(n for n in names if n.startswith("vllm:"))}
    if facts["media"] == "text/event-stream":
        return {**facts, **stream_facts(text)}
    try:
        body = json.loads(text)
    except ValueError:
        return {**facts, "body": "text" if text else "empty"}
    if not isinstance(body, dict):
        return {**facts, "body": type(body).__name__}
    if status >= 400:
        return {**facts, **error_facts(body)}
    return {**facts, **whole_facts(body)}


def context_of(url, token):
    """What the server says it takes, or the context of the service when it does not say."""
    try:
        return int(client.request(url, "/v1/models", token=token, timeout=30).json()["data"][0]["max_model_len"])
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
        return 262144


def ask_all(url, only=(), say=client.say):
    """Facts of every question, by name. No reply at all is a fact too."""
    token, found = client.key(), {}
    for name, path, body, extra in questions(context_of(url, token)):
        if only and name not in only:
            continue
        method = body if body in ("HEAD", "OPTIONS") else None
        try:
            reply = client.request(url, path, None if method else body, token=token, extra=extra, timeout=WAIT, method=method)
            found[name] = facts_of(path, reply.status, reply.kind, reply.text)
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as e:
            found[name] = {"status": f"no reply that can be read: {type(e).__name__}"}
        say(f"{name:<26} {found[name]['status']}")
    return found


# Facts that hang on what the model says, not on the server. Two engines at temperature 0 may differ in a near tie.
OF_THE_MODEL = {"completion_tokens", "finish", "parts", "events", "stop_reason"}
# But not in these questions. The one call has as many tokens on both sides, and more are calls that the client never sees.
OF_THE_SERVER = {"tools_one_call": {"completion_tokens"}}


def differences(ours, theirs, name=None):
    """[(fact, vLLM, rllm, whether it may be the model)] of one question."""
    out = []
    for fact in sorted(set(ours) | set(theirs)):
        a, b = theirs.get(fact, MISSING), ours.get(fact, MISSING)
        if a == b:
            continue
        if isinstance(a, list) and isinstance(b, list) and fact in ("fields", "names"):
            a, b = [x for x in a if x not in b], [x for x in b if x not in a]
            if fact == "fields" and ours.get("finish") != theirs.get("finish"):
                # Why an answer is cut follows from that it was cut, and `finish` is there to be looked at.
                a, b = ([x for x in names if not x.endswith("incomplete_details.reason")] for names in (a, b))
                if not a and not b:
                    continue
        out.append((fact, a, b, fact in OF_THE_MODEL and fact not in OF_THE_SERVER.get(name, ())))
    return out


def unknown(facts, found):
    """What of `found` the known `facts` of a question do not say."""
    status = next(((a, b) for fact, a, b, _ in found if fact == "status"), None)
    split = status is not None and facts.get("status") == status

    def told(fact, a, b):
        if fact not in facts:
            return split and MISSING in (a, b) and fact not in ERROR
        if fact in ("fields", "names") and isinstance(a, list) and isinstance(b, list):
            return all(isinstance(names, list) and all(known(x) if callable(known) else x in known for x in names)
                       for names, known in zip((a, b), facts[fact]))
        return (a, b) == facts[fact]
    return [one for one in found if not told(*one[:3])]


def stale(facts, found):
    """The known facts, and names of `fields`, that do not differ any more."""
    differ = {fact: (a, b) for fact, a, b, _ in found}
    for fact, known in facts.items():
        if fact not in differ:
            yield fact
        elif fact in ("fields", "names"):
            for names, wanted in zip(differ[fact], known):
                yield from (f"{fact} {x}" for x in wanted if x not in names) if isinstance(wanted, (list, tuple)) else ()


def compare(theirs, ours, say=client.say):
    """Prints every difference. Returns the names of the questions with one that is not known."""
    new, model, gone, old = [], [], [], []
    for name in [n for n, *_ in questions() if n in theirs or n in ours]:
        if name not in theirs or name not in ours:
            say(f"MISSING    {name}: asked of one server only")
            new.append(name)
            continue
        why, facts = KNOWN.get(name, ("", {}))
        found = differences(ours[name], theirs[name], name)
        if not found:
            if facts:
                gone.append(name)
            say(f"same       {name}")
            continue
        left = unknown(facts, found)
        old += [f"{name}: {fact}" for fact in stale(facts, found)]
        label = "known" if not left else "the model?" if all(may for *_, may in left) else "DIFFERENT"
        if left:
            (model if label == "the model?" else new).append(name)
        say(f"{label:<10} {name}" + (f": {why}" if len(left) < len(found) else ""))
        for one in found:
            fact, a, b, _ = one
            mark = " (known)" if left and one not in left else ""
            say(f"           {fact}: vLLM {json.dumps(a, ensure_ascii=False)}, rllm {json.dumps(b, ensure_ascii=False)}{mark}")
    say(f"SUMMARY questions={len(theirs)} different={len(new)} model={len(model)} known_but_same={len(gone)} known_facts_but_same={len(old)}")
    if model:
        say("look by hand, the answers of the model differ: " + ", ".join(model))
    if gone:
        say("take out of KNOWN: " + ", ".join(gone))
    if old:
        say("take these facts out of KNOWN: " + ", ".join(old))
    return new


def load(path):
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        return found if isinstance(found, dict) and all(isinstance(v, dict) for v in found.values()) else None
    except (OSError, ValueError):
        return None


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    do = ap.add_subparsers(dest="do", required=True)
    one = do.add_parser("ask", help="ask one server and keep the facts")
    one.add_argument("--url", required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--only", nargs="*", default=[])
    two = do.add_parser("compare", help="compare two files of facts")
    two.add_argument("vllm", type=Path)
    two.add_argument("rllm", type=Path)
    both = do.add_parser("both", help="ask two servers that run at the same time")
    both.add_argument("--vllm", required=True)
    both.add_argument("--rllm", required=True)
    both.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.do == "ask":
        found = ask_all(a.url.rstrip("/"), a.only)
        a.out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
        client.say(f"{len(found)} answers in {a.out}")
        return 0 if all(isinstance(f["status"], int) for f in found.values()) and found else 2
    if a.do == "compare":
        theirs, ours = load(a.vllm), load(a.rllm)
        if not theirs or not ours:
            client.say("cannot read the two files of facts")
            return 2
    else:
        theirs, ours = (ask_all(url.rstrip("/"), a.only) for url in (a.vllm, a.rllm))
    return 1 if compare(theirs, ours) else 0


if __name__ == "__main__":
    sys.exit(client.guarded(main))
