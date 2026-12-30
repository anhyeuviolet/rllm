"""What rllm-server refuses in the fields of a request, for the stand-in servers of the tests: `harmless` of
crates/rllm-server/src/policy.rs, written again. A stand-in that takes what the real server refuses hides the fault from
every test.
"""


def _number(want):
    return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == want


def _is(want):
    return lambda v: v is want


def _empty(kind):
    return lambda v: isinstance(v, kind) and not v


# name -> whether this value asks for nothing
HARMLESS = {
    **dict.fromkeys(("logprobs", "echo", "use_beam_search", "include_stop_str_in_output", "continue_final_message",
                     "return_token_ids", "return_prompt_text"), _is(False)),
    **dict.fromkeys(("include_reasoning", "add_generation_prompt", "skip_special_tokens"), _is(True)),
    **dict.fromkeys(("top_logprobs", "presence_penalty", "frequency_penalty"), _number(0)),
    **dict.fromkeys(("repetition_penalty", "length_penalty", "n", "best_of"), _number(1)),
    "response_format": lambda v: isinstance(v, dict) and v.get("type") == "text",
    **dict.fromkeys(("logit_bias", "mm_processor_kwargs", "media_io_kwargs"), _empty(dict)),
    **dict.fromkeys(("stop_token_ids", "bad_words", "functions", "documents"), _empty(list)),
    **dict.fromkeys(("suffix", "prompt_logprobs", "logprob_token_ids", "allowed_token_ids", "structured_outputs", "chat_template",
                     "truncate_prompt_tokens", "thinking_token_budget", "repetition_detection", "function_call"), lambda v: False),
}
# /tokenize reads this one itself (crates/rllm-server/src/misc.rs).
READ_BY = {"/tokenize": {"add_generation_prompt"}}


def refused(path, body):
    """The message of the 400 that the server gives for the fields of `body`, or None."""
    for fields in (body, body.get("chat_template_kwargs") or {}):
        for name, value in fields.items():
            if value is None or name in READ_BY.get(path, ()):
                continue
            if name in HARMLESS and not HARMLESS[name](value):
                return f"`{name}` is not supported with this value"
    return None
