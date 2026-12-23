#@title 2️⃣ Launch — choose context, reasoning and web search, then run (keep this cell running!) { display-mode: "form" }
VISION = True #@param {type:"boolean"}
CONTEXT_WINDOW = "Max · 1048576, the native limit (default)" #@param ["Max · 1048576, the native limit (default)", "524288", "262144", "131072", "98304", "65536", "49152", "32768", "16384", "8192", "4096"]
KV_CACHE = "auto · best precision that fits the chosen context (default)" #@param ["auto · best precision that fits the chosen context (default)", "f16 · full precision, less context", "q8_0 · 8-bit: higher quality, less context", "q4_0 · 4-bit: the most context"]
REASONING = "Max · xhigh, strength 512 (default)" #@param ["Max · xhigh, strength 512 (default)", "High · strength 256", "Medium · strength 32", "Low · strength 8"]
WEB_SEARCH = "Parallel · free, no key needed (default)" #@param ["Parallel · free, no key needed (default)", "Exa · free tier is rate-limited, best with a key", "DuckDuckGo · free, no key needed", "Off · no web tools"]
AUTO_FALLBACK = True #@param {type:"boolean"}
PARALLEL_API_KEY = "VtYAbqEv6_sOvxUtcGeHI28jHmIpGuxM_talrLr6" #@param {type:"string"}
EXA_API_KEY = "29334ebe-08ca-4c98-8b57-af84986d1464" #@param {type:"string"}
PUBLIC_LINK = "Cloudflare · no account, new link each run (default)" #@param ["Cloudflare · no account, new link each run (default)", "Off · private Colab link only"]
SHOW_INLINE = True #@param {type:"boolean"}
# CONTEXT_WINDOW: "Max" = the biggest window that physically fits this GPU. Muse Glimmer 1.5 has a native
#   1,048,576-token window and hybrid attention: 39 of its 52 layers only keep a 2,048-token sliding window
#   (a fixed ~2,560-cell cache), while 13 global layers keep the full chat (13,312 bytes/token at f16).
#   The planner uses 4/8/16-bit cache precision as needed; a fixed number is honoured the same way.
# KV_CACHE: the chat memory (KV cache, used for both the global and sliding-window layers). 8-bit is almost
#   lossless; 4-bit allows ~2x the context but is a bit less precise.
# REASONING: Muse Glimmer 1.5 has native controllable reasoning — xhigh (Max, 512), high (256), medium (32),
#   low (8) — set via reasoning_effort / --reasoning-effort. There is no "Off" level. Sampling stays at Meta's
#   recommended temperature 1.0, top-p 0.95, top-k 64 for every level.
# AUTO_FALLBACK: if the chosen search service is down or rate-limited, the other free ones are tried automatically.
# API keys are hardcoded above (source of truth). Colab secrets named PARALLEL_API_KEY / EXA_API_KEY are only
#   used if the field above is emptied. A Parallel key raises limits and adds a deep "research" tool.
# PUBLIC_LINK: anyone with the link can use your session. Cloudflare needs no account; the address changes each run.
# SHOW_INLINE: also shows the chat right here in the notebook (private, always works).

# ---------------- advanced (rarely needed) ----------------
MAX_TOKENS = 81920         # longest single reply the chat UI will ask for (-1 = unlimited)
COMPLETION_MODE = False    # set by models that have a raw-completion mode (see the form)
IMAGE_MAX_TOKENS = 1024    # vision: max image tokens (896 px / 14 px patches, 2x merge = 1024 native; model max 4096)
MODE_NOTE = ""
TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 64, 0.0   # Meta / Unsloth recommended sampling for Muse Glimmer 1.5
REPEAT_PENALTY   = 1.0                           # Meta's generation config uses no repetition penalty
PRESENCE_PENALTY = 0.0         # if answers ever loop/repeat, set e.g. 1.0
USE_BUNDLED_TEMPLATE = True    # non-lazy tool-calling template (see prepare_template / Troubleshooting)
KEEP_TOKENS      = 1024        # kept for compatibility; context shifting is OFF for this hybrid SWA model
MIN_FREE_MIB     = 350         # GPU memory that must stay free after loading, so long chats never crash later
MAX_SERVER_RESTARTS = 5
# -----------------------------------------------------------
import os, re, sys, json, time, datetime, subprocess, shutil, socket, threading
import requests
from IPython.display import display, HTML

PROFILE = dict(
    NAME="Muse-Glimmer-1.5-30B",
    N_LAYER=52, N_KV_HEAD=2, HEAD_DIM=128,           # re-read from the GGUF header at run time
    SWA_PERIOD=4,                                    # [local, local, local, global] repeating -> 13 global + 39 SWA layers
    SWA_WINDOW=2048,                                 # sliding-window size of the 39 local layers
    SWA_UBATCH=512,                                  # llama.cpp default -ub -> fixed SWA cache = pad(min(ctx, 2048 + 512), 256) = 2560 cells
    YARN_BASE=0,                                     # native 1,048,576 window; no YaRN extension needed
    CTX_LADDER=[1048576, 524288, 262144, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096],
    KV_AUTO_ORDER=["f16", "q8_0", "q4_0"],           # best precision first at a given context; Max still means the biggest window
    OVERHEAD_MIB=1300,                               # fallback text working-space estimate (refined by llama-fit-params when available)
    DRIVER_MIB=350,                                  # CUDA driver/runtime context not counted by llama-fit-params
    VISION_COMPUTE_MIB=550,                          # image/video encoder compute buffer (weights are added from the mmproj file size)
    CONTEXT_SHIFT=False,                             # hybrid SWA models: keep --context-shift off
    NATIVE_REASONING=True,                           # native reasoning_effort: no prompt protocol, llama.cpp extracts to=self analysis
    CONFIG="/content/atomic_muse_std_config.json",
    TEMPLATE_STYLE="muse", DEFAULT_SYSTEM="",
    IDENTITY="You are Muse Glimmer 1.5 (Muse-Glimmer-1.5-30B), a multimodal assistant by Meta that can read images and video, call web tools and reason carefully before answering.",
)

# ==== PURE-BEGIN  (no side effects: unit-tested outside Colab) ====
import os, re, json, struct

# ---------------------------------------------------------------- Muse Glimmer 1.5 tool template
# Based on Meta's native 290-line chat template shipped in the GGUF, with the
# commentary recipient removed so llama.cpp b13544 selects its Glimmer parser:
# the ATEM tool grammar is non-lazy, so every token of a tool call is constrained
# from the first token (including a tool call that opens a turn after a tool
# result). Meta preamble, knowledge cutoff, current date, numeric reasoning
# strength (low 8 / medium 32 / high 256 / xhigh 512) and control-sequence
# escaping are kept.
MUSE_TOOL_TEMPLATE = r"""{%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set cutoff_date = cutoff_date | default('2026-02-28') -%}
{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: low, medium, high, xhigh.') -}}
{%- endif -%}
{%- set deferred_render_mode = deferred_render_mode | default('tool_name_and_description') -%}

{#- Neutralise control sequences in caller-supplied text so it cannot be
    tokenized as structure. "<|" is broken because every special token has the
    form "<|...|>"; the bare media placeholders are broken because the
    multimodal processor rewrites them positionally and a literal one in text
    would desynchronise placeholders from the attached media. -#}
{%- macro esc(value) -%}
    {{- value | string
        | replace('<|', '< |')
        | replace('<image>', '< image>')
        | replace('<video>', '< video>') -}}
{%- endmacro -%}

{%- macro esc_header(value) -%}
    {{- esc(value) | replace('\r', ' ') | replace('\n', ' ') -}}
{%- endmacro -%}

{%- macro esc_attr(value) -%}
    {{- esc_header(value)
        | replace('&', '&amp;')
        | replace('"', '&quot;')
        | replace("'", '&#39;')
        | replace('<', '&lt;')
        | replace('>', '&gt;') -}}
{%- endmacro -%}

{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- esc(content) -}}
    {%- elif content is not none -%}
        {%- for part in content -%}
            {%- set part_type = part.get('type', '') -%}
            {%- if part_type in ['image', 'input_image', 'image_url'] -%}
                {{- '<|patch|>' -}}
            {%- elif part_type in ['video', 'input_video', 'video_url'] -%}
                {{- '<|video|>' -}}
            {%- elif part_type in ['text', 'input_text', 'output_text'] -%}
                {{- esc(part.get('text', '')) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_atem(tc) -%}
    {%- set args = tc.function.arguments -%}
    {%- if args is not mapping -%}
        {{- raise_exception('This chat template requires tool_call.function.arguments to be a dict (mapping). The jinja sandbox has no JSON parser, so deserialize the arguments string before calling apply_chat_template.') -}}
    {%- endif -%}
    {{- '<atem:function_calls>\n<atem:invoke name="' -}}{{- esc_attr(tc.function.name) -}}{{- '">\n' -}}
    {%- for k, v in args.items() -%}
        {{- '<atem:parameter name="' -}}{{- esc_attr(k) -}}{{- '">' -}}
        {%- if v is boolean -%}
            {%- if v -%}
                true
            {%- else -%}
                false
            {%- endif -%}
        {%- elif v is none -%}
            null
        {%- elif v is mapping or (v is iterable and v is not string) -%}
            {{- esc(v | tojson) -}}
        {%- else -%}
            {{- esc(v) -}}
        {%- endif -%}
        {{- '</atem:parameter>\n' -}}
    {%- endfor -%}
    {{- '</atem:invoke>\n</atem:function_calls>' -}}
{%- endmacro -%}

{#- One function line, as the training renderer prints it. Deferred: name plus description and annotation
    (tool_name_and_description) or annotation only (tool_name_only). Full: "additionalProperties": false is added
    when the schema lacks it, and empty parameters become an empty object schema. -#}
{%- macro fn_line(name, fn, deferred) -%}
    {%- set desc = fn.description if fn.description is defined and fn.description else '' -%}
    {%- set p = fn.parameters if fn.parameters is defined and fn.parameters else {} -%}
    {%- if deferred -%}
        {%- set desc = ('' if deferred_render_mode == 'tool_name_only' else desc ~ ' ') ~ '[deferred: use tool_search to load full schema]' -%}
        {{- '\n{"name": ' ~ esc(name | tojson) ~ ', "description": ' ~ esc(desc | tojson) ~ ', "defer_loading": true}' -}}
    {%- else -%}
        {%- if p is mapping and p | length == 0 -%}
            {%- set p = '{"type": "object", "properties": {}, "additionalProperties": false}' -%}
        {%- elif p is mapping and 'additionalProperties' not in p -%}
            {%- set p = (p | tojson)[:-1] ~ ', "additionalProperties": false}' -%}
        {%- else -%}
            {%- set p = p | tojson -%}
        {%- endif -%}
        {{- '\n{"name": ' ~ esc(name | tojson) ~ ', "description": ' ~ esc(desc | tojson) ~ ', "parameters": ' ~ esc(p) ~ '}' -}}
    {%- endif -%}
{%- endmacro -%}

{#- tools: OpenAI function tools, plus namespace tools {"type": "namespace", "name", "description", "defer_loading",
    "tools": [function, ...]}. In a deferred namespace, functions without their own flag inherit the deferral; only
    when some are true and some explicitly false do the explicitly eager ones keep their full schema. -#}
{%- macro render_tool_defs(tools) -%}
    {{- 'In this environment you have access to a set of tools you can use to answer the user\'s question.\n\n' -}}
    {{- 'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n' -}}
    {{- '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n' -}}
    {{- 'String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n' -}}
    {{- 'Here are the functions available in JSONSchema format:\n' -}}
    {%- set td = namespace(meta='', fns='', loose=false) -%}
    {%- for tool in tools -%}
        {%- if tool.type is defined and tool.type == 'namespace' -%}
            {%- set ns_deferred = tool.defer_loading is defined and tool.defer_loading -%}
            {%- set ns_desc = tool.description if tool.description is defined and tool.description else '' -%}
            {%- set members = tool.tools if tool.tools is defined and tool.tools else [] -%}
            {%- set flags = namespace(t=false, f=false) -%}
            {%- for m in members -%}
                {%- set d = (m.function if m.function is defined else m).defer_loading -%}
                {%- set flags.t = flags.t or d is not sameas false -%}
                {%- set flags.f = flags.f or d is sameas false -%}
            {%- endfor -%}
            {%- if ns_deferred -%}
                {%- set ns_desc = '[deferred: use tool_search to load descriptions and schemas]' if deferred_render_mode == 'tool_name_only' else (ns_desc ~ ' ' if ns_desc else '') ~ '[deferred: use tool_search to discover functions]' -%}
            {%- endif -%}
            {%- set td.meta = td.meta ~ '\n{"name": ' ~ esc(tool.name | tojson) ~ ', "description": ' ~ esc(ns_desc | tojson) ~ (', "has_deferred_functions": true}' if ns_deferred else '}') -%}
            {%- for m in members -%}
                {%- set mfn = m.function if m.function is defined else m -%}
                {%- set eager = flags.t and flags.f and mfn.defer_loading is defined and mfn.defer_loading is sameas false -%}
                {%- if not ns_deferred or eager or deferred_render_mode == 'tool_name_only' -%}
                    {%- set td.fns = td.fns ~ fn_line(tool.name ~ '.' ~ mfn.name, mfn, (not eager) if ns_deferred else (mfn.defer_loading is defined and mfn.defer_loading)) -%}
                {%- endif -%}
            {%- endfor -%}
        {%- else -%}
            {%- set fn = tool.function if tool.function is defined else tool -%}
            {%- set td.meta = td.meta ~ ('' if td.loose else '\n{"name": "", "description": ""}') -%}
            {%- set td.loose = true -%}
            {%- set td.fns = td.fns ~ fn_line(fn.name, fn, fn.defer_loading is defined and fn.defer_loading) -%}
        {%- endif -%}
    {%- endfor -%}
    {{- '// Tool metadata' ~ td.meta ~ '\n// Function schemas' ~ td.fns -}}
    {{- '\n\n' -}}
    {{- 'Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n' -}}
    {{- '(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n' -}}
    {{- 'to=example_tool_name_1.example_function_name_1\n\n' -}}
    {{- '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n' -}}
    {{- '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n' -}}
    {{- '</atem:invoke>\n</atem:function_calls>\n\n' -}}
    {{- 'to=example_tool_name_2.example_function_name_2\n\n' -}}
    {{- '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n' -}}
    {{- '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n' -}}
    {{- '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n' -}}
    {{- '</atem:invoke>\n</atem:function_calls>\n\n' -}}
    {{- 'Tool Use Constraints:\n' -}}
    {{- 'You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.' -}}
{%- endmacro -%}

{%- macro render_valid_recipients(tools) -%}
    {%- set rns = namespace(recipients=[]) -%}
    {{- 'Use the appropriate recipient for each message:\n\n' -}}
    {%- set rns.recipients = rns.recipients + ['"self"'] -%}
    {{- '- "self": private reasoning and tool planning.\n' -}}
    {%- if tools -%}
        {%- set rt = namespace(first=none, names=[]) -%}
        {%- for tool in tools -%}
            {%- if tool.type is defined and tool.type == 'namespace' -%}
                {%- set rt.names = rt.names + [tool.name ~ '.*'] -%}
            {%- elif rt.first is none -%}
                {%- set rt.first = (tool.function if tool.function is defined else tool).name -%}
                {%- set rt.names = rt.names + ['[func_name] (e.g., ' ~ rt.first ~ ')'] -%}
            {%- endif -%}
        {%- endfor -%}
        {#- Sorted by code point, as the training renderer does. -#}
        {%- for name in rt.names | unique(case_sensitive=true) | sort(case_sensitive=true) -%}
            {%- set rns.recipients = rns.recipients + ['"' ~ esc_header(name) ~ '"'] -%}
        {%- endfor -%}
        {{- '- "tool" or "[tool name]": the name of the tool to call.\n' -}}
    {%- endif -%}
    {%- set rns.recipients = rns.recipients + ['"user"'] -%}
    {{- '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n' -}}
    {{- '\n# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.' -}}
{%- endmacro -%}

{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = render_content(messages[0]['content'])
          | replace('Reasoning effort', 'Reasoning strength')
          | replace('Reasoning Effort', 'Reasoning Strength')
          | replace('reasoning effort', 'reasoning strength')
          | replace('REASONING EFFORT', 'REASONING STRENGTH') -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{%- set sys = namespace(parts=['You are an open source large language model trained by Meta Superintelligence Labs', 'Knowledge cutoff: ' ~ cutoff_date ~ '.']) -%}
{%- if current_date -%}
    {%- set sys.parts = sys.parts + ['Current date: ' ~ current_date ~ '.'] -%}
{%- endif -%}
{%- if ns.instructions -%}
    {%- set sys.parts = sys.parts + [ns.instructions] -%}
{%- endif -%}
{%- if tools -%}
    {%- set sys.parts = sys.parts + [render_tool_defs(tools) | trim] -%}
{%- endif -%}
{%- if response_format is defined and response_format is mapping and response_format.get('type') == 'json_schema' and response_format.get('json_schema') is mapping and response_format.json_schema.get('schema') is mapping -%}
    {%- set sys.parts = sys.parts + ["In your final response to the user's latest message the output must adhere to the following json schema: " ~ esc(response_format.json_schema.schema | tojson)] -%}
{%- endif -%}
{%- if 'reasoning strength:' not in ((ns.instructions if ns.instructions else '') | lower) -%}
    {%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}
{%- endif -%}
{%- set sys.parts = sys.parts + [render_valid_recipients(tools) | trim] -%}
{{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
{%- for message in ns.rest -%}
    {%- set role = message['role'] -%}
    {%- set end_token = '<|eom|>' if (not loop.last and ns.rest[loop.index0 + 1]['role'] == role) else '<|eot|>' -%}
    {%- if role in ['system', 'developer'] -%}
        {{- '<|start|>' + role + '<|message|>' -}}
        {{- render_content(message['content']) -}}
        {{- '<|eot|>' -}}
    {%- elif role == 'user' -%}
        {{- '<|start|>user<|message|>' -}}
        {%- if message.get('render_timestamp') and message.get('timestamp') -%}
            {%- set ts = message['timestamp'] -%}
            {%- if ts is string -%}
                {{- '[' ~ esc_header(ts) ~ '] ' -}}
            {%- elif ts.strftime is defined -%}
                {{- '[' ~ (ts.strftime('%a %Y-%m-%d %H:%M %Z') | trim) ~ '] ' -}}
            {%- endif -%}
        {%- endif -%}
        {{- render_content(message['content']) -}}
        {{- '<|eot|>' -}}
    {%- elif role == 'tool' -%}
        {%- set tname = message.get('name') -%}
        {%- if not tname -%}
            {%- set tcid = message.get('tool_call_id') -%}
            {%- set tns = namespace(name=tcid if tcid else '') -%}
            {%- for m in messages -%}
                {%- if m.get('tool_calls') -%}
                    {%- for tc in m['tool_calls'] -%}
                        {%- if tcid is not none and tc.id is defined and tc.id == tcid -%}
                            {%- set tns.name = tc.function.name -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endfor -%}
            {%- set tname = tns.name -%}
        {%- endif -%}
        {%- if not tname -%}
            {{- raise_exception('tool message has no name and no matching tool_call_id') -}}
        {%- endif -%}
        {{- '<|start|>tool ' -}}{{- esc_header(tname) -}}{{- '<|message|><tool_output name="' -}}{{- esc_attr(tname) -}}{{- '">\n' -}}
        {{- render_content(message['content']) -}}
        {{- '\n</tool_output><|eot|>' -}}
    {%- elif role == 'assistant' -%}
        {%- generation %}
        {%- set reasoning = message.get('reasoning_content') or message.get('reasoning') -%}
        {%- if reasoning -%}
            {{- '<|start|>assistant to=self<|message|>' -}}{{- esc(reasoning) -}}{{- '<|eom|>' -}}
        {%- endif -%}
        {%- set body = render_content(message.get('content')) -%}
        {%- if message.get('tool_calls') -%}
            {%- if body -%}
                {#- Inform-then-act history, matching the Glimmer parser: user-visible text with <|eom|> before the tool call. -#}
                {{- '<|start|>assistant to=user<|message|>' + body + '<|eom|>' -}}
            {%- endif -%}
            {%- for tc in message['tool_calls'] -%}
                {{- '<|start|>assistant to=' -}}{{- esc_header(tc.function.name) -}}{{- '<|message|>' -}}
                {{- render_atem(tc) -}}
                {{- (end_token if loop.last else '<|eom|>') -}}
            {%- endfor -%}
        {%- elif body or not reasoning -%}
            {%- set recipient = message.get('recipient') or 'user' -%}
            {%- if recipient == 'user' -%}
                {%- set end_turn = true -%}
            {%- elif recipient == 'self' -%}
                {%- set end_turn = false -%}
            {%- elif message.get('end_turn') is not none -%}
                {%- set end_turn = message.get('end_turn') -%}
            {%- else -%}
                {%- set end_turn = false -%}
            {%- endif -%}
            {{- '<|start|>assistant to=' -}}{{- esc_header(recipient) -}}{{- '<|message|>' -}}
            {{- body -}}
            {{- ('<|eot|>' if end_turn else '<|eom|>') -}}
        {%- endif -%}
        {%- endgeneration %}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%}
"""

# ---------------------------------------------------------------- minimal GGUF header reader
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def read_gguf_meta(path, want_prefixes=("general.", "tokenizer.chat_template"), buf_mb=96):
    """Return {key: value} for the small metadata keys (scalars + strings); big arrays are skipped.
    Pure python, no dependency. Raises ValueError if the file is not a GGUF."""
    with open(path, "rb") as f:
        buf = f.read(buf_mb << 20)
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    ver = struct.unpack_from("<I", buf, 4)[0]
    if ver < 2:
        raise ValueError(f"unsupported GGUF version {ver}")
    n_kv = struct.unpack_from("<Q", buf, 16)[0]
    pos, out = 24, {}

    def rstr(p):
        n = struct.unpack_from("<Q", buf, p)[0]
        return buf[p + 8:p + 8 + n].decode("utf-8", "replace"), p + 8 + n

    def skip(t, p):
        if t in _SCALARS:
            return p + struct.calcsize(_SCALARS[t])
        if t == 8:
            n = struct.unpack_from("<Q", buf, p)[0]
            return p + 8 + n
        if t == 9:
            et, cnt = struct.unpack_from("<IQ", buf, p)
            p += 12
            if et in _SCALARS:
                return p + cnt * struct.calcsize(_SCALARS[et])
            for _ in range(cnt):
                p = skip(et, p)
            return p
        raise ValueError(f"bad GGUF value type {t}")

    for _ in range(n_kv):
        key, pos = rstr(pos)
        t = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        keep = key.startswith(want_prefixes) or key.endswith((".block_count", ".context_length",
               ".head_count_kv", ".head_count", ".embedding_length", ".key_length"))
        if keep and t in _SCALARS:
            out[key] = struct.unpack_from(_SCALARS[t], buf, pos)[0]
            pos += struct.calcsize(_SCALARS[t])
        elif keep and t == 8:
            out[key], pos = rstr(pos)
        else:
            pos = skip(t, pos)
    return out

def model_dims(meta, fallback):
    """(n_layer, n_kv_head, head_dim, n_ctx_train) from GGUF metadata, falling back to the profile."""
    arch = meta.get("general.architecture", "")
    g = lambda k: meta.get(f"{arch}.{k}")
    try:
        n_layer = int(g("block_count") or fallback["N_LAYER"])
        kvh = g("attention.head_count_kv")
        kvh = int(kvh) if isinstance(kvh, (int, float)) and kvh else fallback["N_KV_HEAD"]
        hd = g("attention.key_length")
        if not hd:
            emb, heads = g("embedding_length"), g("attention.head_count")
            hd = (int(emb) // int(heads)) if emb and heads else fallback["HEAD_DIM"]
        return n_layer, kvh, int(hd), int(g("context_length") or 0)
    except Exception:
        return fallback["N_LAYER"], fallback["N_KV_HEAD"], fallback["HEAD_DIM"], 0

def kv_layout(n_layer, fallback):
    """(n_global_layers, n_swa_layers) for a hybrid SWA model whose attention pattern is
    [local, ..., local, global] every `SWA_PERIOD` layers (Muse Glimmer 1.5: 4 -> 39 local + 13 global)."""
    period = int(fallback.get("SWA_PERIOD", 0) or 0)
    if period > 0:
        n_global = n_layer // period
        return n_global, n_layer - n_global
    return n_layer, 0

def swa_cache_cells(ctx, window=0, n_ubatch=512, n_seq=1, align=256):
    """Sliding-window KV cells allocated by llama.cpp (llama_kv_cache_iswa):
    GGML_PAD(min(ctx, n_swa * n_seq + n_ubatch), 256). For Muse on a single slot this is a
    fixed 2,560 cells for every context >= 2,560, independent of the chosen window."""
    if not window or window <= 0 or ctx <= 0:
        return 0
    cells = min(int(ctx), int(window) * max(1, int(n_seq)) + int(n_ubatch))
    return ((cells + align - 1) // align) * align

# ---------------------------------------------------------------- GPU memory planner
KV_BYTES_PER_ELEM = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}   # ggml block sizes

def kv_mib(ctx, kv, dims, swa_cells=0, kv_scale=1.0):
    """KV cache MiB: full-attention layers scale with ctx; SWA layers use the fixed `swa_cells`.
    dims = (n_global_layers, n_swa_layers, n_kv_head, head_dim)."""
    n_global, n_swa, n_kv_head, head_dim = dims
    per_layer_token = 2 * n_kv_head * head_dim * KV_BYTES_PER_ELEM[kv]   # K + V, bytes per token per layer
    mib = (n_global * per_layer_token * ctx + n_swa * per_layer_token * swa_cells) / 1048576.0
    return mib * kv_scale

def plan_candidates(model_mib, total_mib, ladder, target, kv_pref, dims, overhead_mib, min_free_mib,
                    auto_order=None, swa_window=0, swa_ubatch=512, kv_scale=1.0):
    """Ordered (ctx, kv) launch attempts. Largest context first; at equal context the best KV precision first.
    Entries predicted to fit come first; the rest (a safety net if the estimate is too pessimistic) follow."""
    kv_order = {"auto": auto_order or ["q8_0", "q4_0"], "f16": ["f16"], "q8_0": ["q8_0"], "q4_0": ["q4_0"]}[kv_pref]
    sizes = [c for c in ladder if c <= target]
    fit, nofit = [], []
    for c in sizes:
        swa_cells = swa_cache_cells(c, swa_window, swa_ubatch)
        for kv in kv_order:
            need = model_mib + kv_mib(c, kv, dims, swa_cells, kv_scale) + overhead_mib + min_free_mib
            (fit if need <= total_mib else nofit).append((c, kv))
    return fit + [x for x in nofit if x[1] == kv_order[-1]][:3]

def yarn_args(ctx, yarn_base):
    """llama-server flags for contexts beyond the model's trained window (not used for Muse: YARN_BASE=0)."""
    if not yarn_base or ctx <= yarn_base:
        return []
    scale = round(ctx / yarn_base * 2) / 2          # 1.5, 2.0, ...
    return ["--rope-scaling", "yarn", "--rope-scale", str(scale), "--yarn-orig-ctx", str(yarn_base)]

def tool_cap_chars(ctx):
    """Max characters one web-tool result may add to the conversation (~1/8 of the window, 3 chars/token)."""
    return int(min(30000, max(5000, ctx * 0.375)))

def parse_fit_params(text):
    """Parse `llama-fit-params --fit-print on` rows (device model_MiB context_MiB compute_MiB).
    Sums CUDA devices; returns {'model','context','compute'} or None."""
    vals = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].upper().startswith("CUDA") and all(p.isdigit() for p in parts[1:4]):
            for key, idx in (("model", 1), ("context", 2), ("compute", 3)):
                vals[key] = vals.get(key, 0) + int(parts[idx])
    return vals if vals.get("model", 0) > 0 else None


# ---------------------------------------------------------------- web UI tarball (any archive layout)
def extract_ui(tgz, dest):
    """Unpack llama-<tag>-ui.tar.gz into `dest`, whatever the top-level layout is: the directory that
    holds index.html (shallowest one) becomes `dest`."""
    import tarfile, shutil
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with tarfile.open(tgz) as t:
        try:
            t.extractall(tmp, filter="data")
        except TypeError:                       # Python without extraction filters
            t.extractall(tmp)
    root, best = None, 10**6
    for r, _dirs, files in os.walk(tmp):
        if "index.html" in files:
            depth = os.path.relpath(r, tmp).count(os.sep)
            if depth < best:
                best, root = depth, r
    if root is None:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("the UI archive has no index.html")
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return dest


# ---------------------------------------------------------------- vision-encoder sources (cross-repo fallbacks)
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
ATOMIC_STD_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-GGUF"
# AtomicChat's standard repo ships only BF16/F16 projectors (3.85 GB, too large to share a 15 GB T4 with IQ3_XXS);
# Unsloth ships architecture-identical Q4_K_M (1.66 GB) and Q8_0 (2.06 GB) projectors. Ordered fallbacks:
MMPROJ_SOURCES = {
    "Q4_K_M": [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
               (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
               (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
    "Q8_0": [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
             (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
             (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
    "BF16": [(ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
             (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
    "F16": [(ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-F16.gguf"),
            (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
            (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
}

def mmproj_candidates(quant):
    """Ordered (repo_id, filename) vision-encoder sources for the chosen quant, with cross-repo fallbacks."""
    if quant in MMPROJ_SOURCES:
        return list(MMPROJ_SOURCES[quant])
    return [(ATOMIC_STD_REPO, f"mmproj-Muse-Glimmer-1.5-30B-{quant}.gguf")]


# ---------------------------------------------------------------- choose a GGUF file in a repo listing
def pick_gguf(files, quant, preference, exact_name=None):
    """-> (filename, quant_used) or None. Exact name first, then the requested quant, then the next best.
    Vision projectors, drafters, MTP files, shards and LoRA adapters are never model choices."""
    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "/" not in f
                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and "lora" not in f.lower()
                   and not re.search(r"-\d{5}-of-\d{5}", f))
    if exact_name and exact_name in ggufs:
        return exact_name, quant
    order = preference[preference.index(quant):] if quant in preference else list(preference)
    order += [q for q in preference if q not in order]
    for q in order:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(q) + r"(?![A-Za-z0-9_])", re.I)
        hit = [f for f in ggufs if pat.search(f)]
        if hit:
            return hit[0], q
    return None


# ---------------------------------------------------------------- tiny PNG for the vision self-test
def make_png_solid(w, h, rgb):
    """A valid w x h solid-colour PNG (no imaging library needed)."""
    import zlib
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgb) * w
    raw = row * h
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def pick_mmproj(files, preferred="", preference=None):
    """Vision-encoder GGUF in a repo listing: the preferred name, else the first matching quant in
    `preference` (default Q4_K_M > Q8_0 > BF16 > F16), else anything called mmproj*."""
    cands = sorted(f for f in files if f.lower().startswith("mmproj") and f.lower().endswith(".gguf") and "/" not in f)
    if preferred and preferred in cands:
        return preferred
    pref = list(preference or [])
    order = list(pref)
    if preferred and pref:
        for i, q in enumerate(pref):
            if q.lower() in preferred.lower():
                order = pref[i:] + pref[:i]
                break
    for q in order:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(q) + r"(?![A-Za-z0-9_])", re.I)
        hit = [f for f in cands if pat.search(f)]
        if hit:
            return hit[0]
    return cands[0] if cands else ""
# ==== PURE-END ====


LOG, TLOG = "/content/llama-server.log", "/content/tunnel.log"
CONFIG = PROFILE["CONFIG"]
WEB_SCRIPT, MCP_CONFIG = "/content/colab_web_mcp.py", "/content/colab_mcp.json"
TEMPLATE_FILE = "/content/chat_template_tools.jinja"
WEBUI_DIR = "/content/webui"
MiB = 1048576
LOCAL = requests.Session()
LOCAL.trust_env = False       # talk to the local server/tunnel directly, never through a proxy

def free_port(start):
    """First port from `start` that nothing else is using."""
    for p in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            try:
                sk.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"No free port found near {start}")

def secret(name, typed):
    if typed.strip():
        return typed.strip()
    try:
        from google.colab import userdata
        return (userdata.get(name) or "").strip()
    except Exception:
        return ""

def gpu_mem():
    """(used MiB, total MiB) summed over GPUs, or (None, None)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        used = total = 0
        for line in out.strip().splitlines():
            u, t = line.split(",")
            used += int(u); total += int(t)
        return (used, total) if total else (None, None)
    except Exception:
        return None, None

TOGGLE_JS = r'''/* Injected by the notebook (tpuchat-v2): "Allow tool calls" switch inside the chat box,
   right after the + button. Applies instantly - never reloads the page, so a running
   answer (text or reasoning) is never interrupted. The choice is saved per browser. */
(function () {
  "use strict";
  if (window.__tpuchatAllowTools) return;
  window.__tpuchatAllowTools = true;

  var STATE_KEY = "tpuchat.allowTools";
  var TOOL_NAMES = ["web_search", "web_fetch", "web_research"];
  /* localStorage lists the official UI reads exactly once, at startup */
  var STORE_KEYS = ["LlamaUi.alwaysAllowedTools", "LlamaCppWebui.alwaysAllowedTools"];
  /* permission keys the UI derives for these tools (toolKey(): server:/mcp-<id>:/custom:) */
  var PERM_KEYS = [];
  var JUNK_KEYS = [];
  TOOL_NAMES.forEach(function (n) {
    PERM_KEYS.push("server:" + n, "mcp-web:" + n, "mcp-web:" + n.replace(/^web_/, ""), "custom:" + n);
  });
  ["web_web_search", "web_web_fetch", "web_web_research"].forEach(function (n) {
    JUNK_KEYS.push("server:" + n, "mcp-web:" + n, "custom:" + n);
  });
  TOOL_NAMES.forEach(function (n) {
    JUNK_KEYS.push("browser:" + n, "mcp:" + n);
  });

  function isOn() {
    try { var v = localStorage.getItem(STATE_KEY); return v === null ? true : v === "1"; }
    catch (e) { return true; }
  }
  function readList(k) {
    try {
      var a = JSON.parse(localStorage.getItem(k) || "[]");
      return Array.isArray(a) ? a.filter(function (x) { return typeof x === "string"; }) : [];
    } catch (e) { return []; }
  }
  function writeList(k, list) {
    try { localStorage.setItem(k, JSON.stringify(list)); } catch (e) {}
  }
  function cleanAndWrite(k, set) {
    JUNK_KEYS.forEach(function (p) { delete set[p]; });
    writeList(k, Object.keys(set));
  }
  function syncPerms(on) {
    STORE_KEYS.forEach(function (k) {
      var set = {};
      readList(k).forEach(function (x) { set[x] = 1; });
      PERM_KEYS.forEach(function (p) { if (on) set[p] = 1; else delete set[p]; });
      cleanAndWrite(k, set);
    });
  }
  function allowSaved(tool) {
    var keys = ["server:" + tool, "mcp-web:" + tool, "mcp-web:" + tool.replace(/^web_/, ""), "custom:" + tool];
    STORE_KEYS.forEach(function (k) {
      var set = {};
      readList(k).forEach(function (x) { set[x] = 1; });
      keys.forEach(function (p) { set[p] = 1; });
      cleanAndWrite(k, set);
    });
  }
  /* runs before the UI boots: the app picks this list up when it initializes */
  syncPerms(isOn());

  /* -------------- live plumbing (no reload: streaming is never interrupted) -------------- */

  var sessionAll = false;            /* "allow this session" covers all web tools until OFF again */
  var seenCard = { tool: "", t: 0 }; /* built-in permission card the user may act on */

  function isWebTool(t) { return typeof t === "string" && /^web_/.test(t); }

  /* Fetch gate - active only while the switch is OFF. Covers the one case localStorage
     cannot: web tools the UI still holds in its in-memory allowed set from an earlier
     boot, which would otherwise run silently instead of asking. */
  var origFetch = window.fetch.bind(window);
  window.fetch = function () {
    try {
      var input = arguments[0], init = arguments[1];
      var url = typeof input === "string" ? input : (input && input.url) || "";
      var method = ((init && init.method) || (input && input.method) || "GET").toUpperCase();
      if (method === "POST" && /\/tools\/?$/.test(String(url).split("?")[0]) &&
          init && typeof init.body === "string") {
        var tool = null;
        try { tool = (JSON.parse(init.body) || {}).tool; } catch (e) {}
        if (isWebTool(tool) && !isOn() && !sessionAll &&
            !(seenCard.tool === tool && Date.now() - seenCard.t < 8000)) {
          return gate(tool, arguments);
        }
      }
    } catch (e) { /* never break the app */ }
    return origFetch.apply(null, arguments);
  };

  var activeFinish = null;   /* decision callback of the currently open prompt */
  var gateChain = Promise.resolve();
  function gate(tool, args) {
    var run = function () {
      return new Promise(function (resolve) {
        var settled = false;
        var signal = args[1] && args[1].signal;
        function finish(allow, remember) {
          if (settled) return;
          settled = true;
          activeFinish = null;
          hideGateCard();
          if (remember) sessionAll = true;
          if (remember === "saved") allowSaved(tool);
          if (allow) resolve(origFetch.apply(null, args));
          else resolve(new Response(JSON.stringify({
                   error: "Blocked by the user: the Allow tool calls switch is OFF in the chat box. Turn it ON (green) to run web tools without asking."
                 }), { status: 403, statusText: "Blocked",
                      headers: { "Content-Type": "application/json" } }));
        }
        function abortNow() {
          if (settled) return;
          settled = true;
          activeFinish = null;
          hideGateCard();
          resolve(Promise.reject(new DOMException("The tool call was aborted.", "AbortError")));
        }
        if (signal) {
          if (signal.aborted) { abortNow(); return; }
          signal.addEventListener("abort", abortNow, { once: true });
        }
        showGateCard(tool, finish);
      });
    };
    gateChain = gateChain.then(run, run);
    return gateChain;
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  var gateEl = null;
  function showGateCard(tool, finish) {
    hideGateCard();
    var d = document.createElement("div");
    d.id = "tpu-gate-card";
    d.setAttribute("role", "dialog");
    d.setAttribute("aria-label", "Tool call permission");
    d.innerHTML = '<div class="t">The model wants to run <b>' + esc(tool) + "</b></div>" +
      '<div class="s">The "Allow tool calls" switch is OFF, so this call needs your OK.</div>' +
      '<div class="row">' +
      '<button type="button" data-a="once">Allow once</button>' +
      '<button type="button" data-a="session">Allow this session</button>' +
      '<button type="button" data-a="saved">Always allow</button>' +
      '<button type="button" data-a="deny" class="deny">Deny</button>' +
      "</div>";
    d.addEventListener("click", function (e) {
      var b = e.target && e.target.closest ? e.target.closest("button[data-a]") : null;
      if (!b) return;
      var a = b.getAttribute("data-a");
      finish(a !== "deny", a === "session" ? "session" : (a === "saved" ? "saved" : null));
    });
    (document.body || document.documentElement).appendChild(d);
    gateEl = d;
    activeFinish = finish;
  }
  function hideGateCard() {
    if (gateEl) { try { gateEl.remove(); } catch (e) {} gateEl = null; }
  }
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && activeFinish) activeFinish(false, null);
  }, true);

  /* Watch the built-in permission card ("Allow use of <tool> ..."). While the switch is
     ON, approve it automatically (only needed when the in-memory set is missing keys,
     e.g. the switch was turned ON mid-session). While OFF, just remember it so a call
     the user just approved by hand is never asked twice. */
  function scanForCard() {
    var btns = document.getElementsByTagName("button");
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if ((b.textContent || "").trim() !== "Allow once") continue;
      var root = b.parentElement, cardText = "";
      for (var k = 0; k < 7 && root; k++, root = root.parentElement) {
        cardText = root.textContent || "";
        if (cardText.indexOf("Allow use of ") >= 0) break;
      }
      if (cardText.indexOf("Allow use of ") < 0) continue;
      var m = cardText.match(/Allow use of\s+([A-Za-z0-9_.-]+)/);
      if (m) { seenCard.tool = m[1]; seenCard.t = Date.now(); }
      if (isOn() && !b.dataset.tpuDone) {
        b.dataset.tpuDone = "1";
        try { b.click(); } catch (e) {}
      }
    }
  }

  /* -------------- the switch, rendered inside the composer after the + button -------------- */

  var CSS_TEXT =
    "#tpu-allow-tools{display:inline-flex;align-items:center;gap:7px;height:32px;padding:0 12px;" +
    "border-radius:999px;border:1px solid rgba(148,163,184,.35);background:rgba(100,116,139,.14);" +
    "color:inherit;opacity:.85;font:600 12px/1 ui-sans-serif,system-ui,-apple-system,sans-serif;" +
    "cursor:pointer;user-select:none;white-space:nowrap;flex:0 0 auto;" +
    "transition:border-color .15s,background .15s,opacity .15s}" +
    "#tpu-allow-tools:hover{opacity:1;border-color:rgba(148,163,184,.6)}" +
    "#tpu-allow-tools .dot{width:8px;height:8px;border-radius:50%;background:#64748b;flex:0 0 auto;" +
    "transition:background .15s,box-shadow .15s}" +
    "#tpu-allow-tools.on{border-color:rgba(34,197,94,.55);background:rgba(34,197,94,.13);opacity:1}" +
    "#tpu-allow-tools.on .dot{background:#22c55e;box-shadow:0 0 7px rgba(34,197,94,.8)}" +
    "#tpu-allow-tools.on .lbl{color:#16a34a}" +
    "#tpu-allow-tools .lbl-short{display:none}" +
    "#tpu-gate-card{position:fixed;left:50%;bottom:96px;transform:translateX(-50%);z-index:2147483000;" +
    "width:min(440px,calc(100vw - 24px));padding:14px 16px;border-radius:14px;color:#e2e8f0;" +
    "background:#0f172a;border:1px solid rgba(148,163,184,.3);box-shadow:0 12px 40px rgba(0,0,0,.45);" +
    "font:400 13px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif;animation:tpu-pop .16s ease-out}" +
    "#tpu-gate-card .t{font-weight:600;margin-bottom:2px}" +
    "#tpu-gate-card .s{opacity:.75;margin-bottom:10px}" +
    "#tpu-gate-card .row{display:flex;flex-wrap:wrap;gap:8px}" +
    "#tpu-gate-card button{all:unset;cursor:pointer;padding:6px 12px;border-radius:8px;" +
    "font:600 12px/1 ui-sans-serif,system-ui,sans-serif;color:inherit;" +
    "border:1px solid rgba(148,163,184,.4);background:rgba(148,163,184,.12)}" +
    "#tpu-gate-card button:hover{background:rgba(148,163,184,.24)}" +
    "#tpu-gate-card button.deny{border-color:rgba(239,68,68,.5);color:#f87171}" +
    "@keyframes tpu-pop{from{opacity:0;transform:translateX(-50%) translateY(6px)}" +
    "to{opacity:1;transform:translateX(-50%) translateY(0)}}" +
    "@media (prefers-color-scheme: dark){#tpu-allow-tools.on .lbl{color:#4ade80}}" +
    "@media (prefers-color-scheme: light){#tpu-gate-card{background:#fff;color:#0f172a;" +
    "border-color:#cbd5e1;box-shadow:0 12px 40px rgba(15,23,42,.18)}}" +
    "@media (max-width:640px){#tpu-allow-tools{height:28px;padding:0 9px;gap:5px;font-size:11px}" +
    "#tpu-allow-tools .lbl-long{display:none}#tpu-allow-tools .lbl-short{display:inline}" +
    "#tpu-gate-card{bottom:84px}}";

  var chip = null;
  function paint() {
    if (!chip) return;
    var on = isOn();
    chip.classList.toggle("on", on);
    chip.setAttribute("aria-checked", on ? "true" : "false");
    var long = chip.querySelector(".lbl-long"), short = chip.querySelector(".lbl-short");
    if (long) long.textContent = "Allow tool calls: " + (on ? "ON" : "OFF");
    if (short) short.textContent = "Tools: " + (on ? "ON" : "OFF");
  }
  function buildChip() {
    try {
      var css = document.createElement("style");
      css.id = "tpu-allow-tools-css";
      css.textContent = CSS_TEXT;
      document.head.appendChild(css);
    } catch (e) {}
    var b = document.createElement("button");
    b.id = "tpu-allow-tools";
    b.type = "button";
    b.setAttribute("role", "switch");
    b.setAttribute("aria-label", "Allow tool calls");
    b.title = "ON: web tools (search / fetch) run without asking. OFF: each web tool call asks first. " +
      "Applies instantly - no reload, typing and generating continue undisturbed.";
    b.innerHTML = '<span class="dot"></span><span class="lbl lbl-long"></span><span class="lbl lbl-short"></span>';
    /* keep the composer textarea focused and never trigger the + menu or a form submit */
    ["mousedown", "pointerdown", "touchstart", "touchend"].forEach(function (ev) {
      b.addEventListener(ev, function (e) { e.preventDefault(); e.stopPropagation(); });
    });
    b.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
      var next = !isOn();
      try { localStorage.setItem(STATE_KEY, next ? "1" : "0"); } catch (err) {}
      syncPerms(next);
      if (!next) sessionAll = false;   /* a fresh OFF period asks again */
      paint();
      /* turning ON while a call is waiting for permission: let it through */
      if (next && activeFinish) activeFinish(true, "session");
      try {
        window.dispatchEvent(new StorageEvent("storage", { key: STATE_KEY, newValue: next ? "1" : "0" }));
      } catch (err) {}
    });
    paint();
    return b;
  }
  function ensureChip() {
    var host = document.querySelector("button.file-upload-button");
    if (!host || !host.isConnected) return false;
    if (!chip) chip = buildChip();
    /* preferred spot: the left group that holds the + button, next to it */
    var group = host.closest(".mr-auto") || host.parentElement;
    if (!group) return false;
    if (chip.isConnected && chip.parentElement === group) return true;
    try { group.appendChild(chip); paint(); } catch (e) { return false; }
    return true;
  }

  window.addEventListener("storage", function (e) {
    if (e && e.key === STATE_KEY) { try { paint(); } catch (err) {} }
  });

  /* -------------- keep-alive: survive Svelte re-renders and route changes -------------- */

  var scanTimer = 0, chipTimer = 0;
  function scheduleScan() {
    if (scanTimer) return;
    scanTimer = setTimeout(function () { scanTimer = 0; try { scanForCard(); } catch (e) {} }, 120);
  }
  function scheduleChip() {
    if (chipTimer) return;
    chipTimer = setTimeout(function () { chipTimer = 0; try { ensureChip(); } catch (e) {} }, 150);
  }
  function start() {
    try {
      var mo = new MutationObserver(function (muts) {
        scheduleChip();
        for (var i = 0; i < muts.length; i++) {
          var nodes = muts[i].addedNodes;
          for (var j = 0; j < nodes.length; j++) {
            var n = nodes[j];
            if (n.nodeType === 1 && (n.textContent || "").indexOf("Allow use of ") >= 0) {
              scheduleScan();
              return;
            }
          }
        }
      });
      mo.observe(document.documentElement, { childList: true, subtree: true });
    } catch (e) {}
    setInterval(function () {
      try { ensureChip(); } catch (e) {}
      try { scanForCard(); } catch (e) {}
    }, 1500);
    try { ensureChip(); } catch (e) {}
    console.info("[tpuchat] Allow tool calls switch installed (in the chat box, next to +)");
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();'''


WEB_MCP_SOURCE = r'''#!/usr/bin/env python3
"""Colab web tools: a tiny stdio MCP server for llama-server (--mcp-servers-config).

Gives the model web_search / web_fetch (and web_research when a Parallel key is set), backed by:
  parallel   - Parallel MCP (https://mcp.parallel.ai/mcp), free without a key
  exa        - Exa MCP (https://mcp.exa.ai/mcp), free tier is rate limited, key optional
  duckduckgo - DuckDuckGo search (ddgs) + direct page download, no key
If the chosen backend fails (rate limit, network, timeout) the next one is tried, and EVERY call is
bounded by a hard deadline (WEB_DEADLINE, default 80 s): a slow backend can never leave the chat
hanging, and the answer always comes back before a proxy (Cloudflare: 100 s) would cut the request.

Settings come from environment variables set by the notebook:
  WEB_BACKEND        parallel | exa | duckduckgo        (default parallel)
  PARALLEL_API_KEY   optional, higher limits + adds web_research
  EXA_API_KEY        optional
  WEB_FALLBACK       1 = try other backends on failure  (default 1)
  WEB_MAX_CHARS      cap on characters returned per call (set by the notebook from the context size)
  WEB_DEADLINE       hard limit in seconds for one tool call (default 80)
Only JSON-RPC goes to stdout; diagnostics go to stderr.
"""
import json, os, re, sys, time, html, threading, urllib.request, urllib.error

BACKEND = os.environ.get("WEB_BACKEND", "parallel").strip().lower() or "parallel"
PARALLEL_KEY = os.environ.get("PARALLEL_API_KEY", "").strip()
EXA_KEY = os.environ.get("EXA_API_KEY", "").strip()
FALLBACK = os.environ.get("WEB_FALLBACK", "1") != "0"
MAX_CHARS = int(os.environ.get("WEB_MAX_CHARS", "12000") or 12000)
DEADLINE = float(os.environ.get("WEB_DEADLINE", "80") or 80)
HTTP_TIMEOUT = 25
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"


def log(*a):
    print("[colab-web]", *a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------- remote MCP client
class RemoteMCP:
    """Minimal Streamable-HTTP MCP client (JSON or SSE replies)."""

    def __init__(self, url, headers=None, timeout=HTTP_TIMEOUT):
        self.url, self.timeout, self.sid = url, timeout, None
        self.headers = {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "User-Agent": "colab-llama/5"}
        self.headers.update(headers or {})
        self._id = 0

    def _post(self, payload, want_reply=True):
        h = dict(self.headers)
        if self.sid:
            h["Mcp-Session-Id"] = self.sid
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                     headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                sid = r.headers.get("Mcp-Session-Id")
                if sid:
                    self.sid = sid
                ctype = (r.headers.get("Content-Type") or "").lower()
                body = r.read().decode("utf-8", errors="replace")   # always UTF-8 (no mojibake)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} from {self.url}: {detail}")
        if not want_reply:
            return None
        msgs = []
        if "event-stream" in ctype:
            data_lines = []
            for line in body.splitlines() + [""]:          # SSE: blank line ends an event
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
                elif line.strip() == "":
                    if data_lines:
                        try:
                            msgs.append(json.loads("\n".join(data_lines)))
                        except ValueError:
                            pass
                        data_lines = []
        elif body.strip():
            j = json.loads(body)
            msgs = j if isinstance(j, list) else [j]
        for m in msgs:
            if isinstance(m, dict) and m.get("id") == payload.get("id"):
                return m
        for m in msgs:                                      # some servers reply with id null on errors
            if isinstance(m, dict) and "error" in m:
                return m
        raise RuntimeError("No reply from MCP server")

    def _rpc(self, method, params=None):
        self._id += 1
        reply = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
        if "error" in reply:
            err = reply["error"]
            raise RuntimeError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
        return reply.get("result", {})

    def call(self, tool, args):
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "colab-llama", "version": "5"}})
        try:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, want_reply=False)
        except Exception:
            pass
        res = self._rpc("tools/call", {"name": tool, "arguments": args})
        text = result_text(res)
        if res.get("isError"):
            raise RuntimeError(text or "tool error")
        return text


def result_text(res):
    parts = []
    for c in res.get("content") or []:
        if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
            parts.append(c["text"])
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"], ensure_ascii=False, indent=1))
    return "\n".join(parts).strip()


# ----------------------------------------------------------------- backends  (each takes: args, timeout)
def _queries(a):
    q = a.get("query") or ""
    qs = a.get("search_queries") or []
    if isinstance(qs, str):
        qs = [qs]
    qs = [str(x).strip() for x in qs if str(x).strip()]
    if q.strip() and q.strip() not in qs:
        qs.insert(0, q.strip())
    return qs[:5]


def _urls(a):
    u = a.get("urls") or a.get("url") or []
    if isinstance(u, str):
        u = re.split(r"[\s,]+", u)
    out = []
    for x in u:
        x = str(x).strip().strip("<>\"'")
        if x and not re.match(r"^https?://", x, re.I):
            x = "https://" + x
        if x and x not in out:
            out.append(x)
    return out[:10]


def _phdr():
    return {"Authorization": f"Bearer {PARALLEL_KEY}"} if PARALLEL_KEY else {}


def parallel_search(a, timeout):
    qs = _queries(a)
    objective = (a.get("objective") or "").strip() or (qs[0] if qs else "")
    return RemoteMCP("https://mcp.parallel.ai/mcp", _phdr(), timeout).call(
        "web_search", {"objective": objective[:4000], "search_queries": qs or [objective[:200]]})


def parallel_fetch(a, timeout):
    args = {"urls": _urls(a)}
    if a.get("objective"):
        args["objective"] = str(a["objective"])[:200]
    if a.get("full_content"):
        args["full_content"] = True
    return RemoteMCP("https://mcp.parallel.ai/mcp", _phdr(), timeout).call("web_fetch", args)


def parallel_research(a, timeout):
    args = {"input": str(a.get("question") or a.get("input") or a.get("query") or "")[:20000]}
    return RemoteMCP("https://mcp.parallel.ai/mcp", _phdr(), timeout).call("web_research", args)


def _exa(timeout):
    hdr = {"Authorization": f"Bearer {EXA_KEY}"} if EXA_KEY else {}
    return RemoteMCP("https://mcp.exa.ai/mcp", hdr, timeout)


def exa_search(a, timeout):
    qs = _queries(a)
    args = {"query": " ".join(qs[:1]) or a.get("objective", ""), "numResults": 8}
    if a.get("objective"):
        args["objective"] = str(a["objective"])[:4000]
    return _exa(timeout).call("web_search_exa", args)


def exa_fetch(a, timeout):
    return _exa(timeout).call("web_fetch_exa", {"urls": _urls(a),
                                                "maxCharacters": 60000 if a.get("full_content") else 8000})


def ddg_search(a, timeout):
    try:
        from ddgs import DDGS
    except ImportError:
        raise RuntimeError("ddgs is not installed (pip install ddgs)")
    out, seen = [], set()
    for q in _queries(a)[:3] or [a.get("objective", "")]:
        try:
            hits = DDGS(timeout=min(15, timeout)).text(q, max_results=8) or []
        except TypeError:                       # very old ddgs without the timeout kwarg
            hits = DDGS().text(q, max_results=8) or []
        for r in hits:
            url = r.get("href") or r.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            out.append(f"## {r.get('title','')}\nURL: {url}\n{r.get('body','')}")
    if not out:
        raise RuntimeError("DuckDuckGo returned no results")
    return "\n\n".join(out)


def _download(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(3_000_000)
        cs = r.headers.get_content_charset() or "utf-8"
        ctype = (r.headers.get("Content-Type") or "").lower()
    try:
        txt = raw.decode(cs, errors="replace")
    except LookupError:
        txt = raw.decode("utf-8", errors="replace")
    if "html" not in ctype and "<html" not in txt[:2000].lower():
        return txt
    try:
        import trafilatura
        ext = trafilatura.extract(txt, url=url, include_links=False, include_tables=True,
                                  output_format="markdown")
        if ext and len(ext) > 200:
            return ext
    except Exception:
        pass
    txt = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", txt)
    txt = re.sub(r"(?s)<[^>]+>", " ", txt)
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n\n", html.unescape(txt))).strip()


def direct_fetch(a, timeout):
    urls, parts = _urls(a), []
    if not urls:
        raise RuntimeError("no valid URL given")
    per = max(3000, MAX_CHARS // len(urls))
    for u in urls[:5]:
        try:
            parts.append(f"# {u}\n{_download(u, min(timeout, 20))[:per]}")
        except Exception as e:
            parts.append(f"# {u}\n(could not load: {e})")
    return "\n\n".join(parts)


SEARCH = {"parallel": parallel_search, "exa": exa_search, "duckduckgo": ddg_search}
FETCH = {"parallel": parallel_fetch, "exa": exa_fetch, "duckduckgo": direct_fetch}


def _call_bounded(fn, args, seconds):
    """Run fn(args, seconds) in a worker thread and give up after `seconds` (the worker is a daemon)."""
    box = {}

    def work():
        try:
            box["r"] = fn(args, seconds)
        except BaseException as e:          # noqa: BLE001 - reported to the caller
            box["e"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(max(0.5, seconds))
    if t.is_alive():
        raise TimeoutError(f"no answer within {seconds:.0f}s")
    if "e" in box:
        raise box["e"]
    return box["r"]


def run_with_fallback(table, args, budget=None):
    """Try the chosen backend, then the others; the WHOLE call is bounded by `budget` seconds."""
    t0 = time.time()
    budget = DEADLINE if budget is None else budget
    order = [BACKEND] + ([b for b in ("parallel", "duckduckgo", "exa") if b != BACKEND] if FALLBACK else [])
    errors = []
    todo = [b for b in order if b in table]
    for i, b in enumerate(todo):
        left = budget - (time.time() - t0)
        if left < 3:
            errors.append(f"{b}: skipped (out of time)")
            break
        # fair slice: a hung backend must never starve the fallbacks that come after it
        per = min(HTTP_TIMEOUT, max(3.0, (left - 1) / (len(todo) - i)))
        try:
            text = _call_bounded(table[b], args, per)
            if text and text.strip():
                note = "" if b == BACKEND else f"[results from {b}; {BACKEND} was unavailable]\n"
                return note + text
            raise RuntimeError("empty result")
        except Exception as e:              # noqa: BLE001
            msg = str(e) or type(e).__name__
            log(f"{b} failed: {msg[:300]}")
            errors.append(f"{b}: {msg[:160]}")
    raise RuntimeError("all web backends failed - " + " | ".join(errors))


def trim(text, limit):
    if len(text) <= limit:
        return text
    cut = text[:limit]
    nl = cut.rfind("\n")
    if nl > limit * 0.7:
        cut = cut[:nl]
    return cut + "\n\n[...truncated to fit the context window]"


# ----------------------------------------------------------------- MCP server side
TOOLS = [
    {"name": "search",
     "description": ("Search the web for current information. Returns titles, URLs and text excerpts. "
                     "Use for anything recent, factual, or that you are unsure about."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Short keyword search query, 3-8 words."},
         "objective": {"type": "string", "description": "Optional: one sentence on what you want to find."}},
         "required": ["query"]}},
    {"name": "fetch",
     "description": "Read one or more web pages (e.g. URLs from web_search) and return their main text.",
     "inputSchema": {"type": "object", "properties": {
         "urls": {"type": "array", "items": {"type": "string"}, "description": "Page URLs to read (1-3)."},
         "objective": {"type": "string", "description": "Optional: what to look for on the pages."},
         "full_content": {"type": "boolean", "description": "Return the whole page instead of the relevant parts."}},
         "required": ["urls"]}},
]
if BACKEND == "parallel" and PARALLEL_KEY:
    TOOLS.append({"name": "research",
                  "description": ("Deep research on ONE broad question; returns a cited answer. Slow (up to ~80 s) "
                                  "and uses credits - prefer search + fetch unless the question needs many sources."),
                  "inputSchema": {"type": "object", "properties": {
                      "question": {"type": "string", "description": "The research question."}},
                      "required": ["question"]}})


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None                                          # notification
    if method == "initialize":
        pv = (msg.get("params") or {}).get("protocolVersion") or "2025-06-18"
        return {"protocolVersion": pv, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "colab-web", "version": "5.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        p = msg.get("params") or {}
        name, args = p.get("name"), p.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"query": args}
        if not isinstance(args, dict):
            args = {"query": str(args)}
        try:
            if name in ("search", "web_search"):
                if not _queries(args) and not args.get("objective"):
                    raise RuntimeError("web_search needs a 'query'")
                text = run_with_fallback(SEARCH, args)
            elif name in ("fetch", "web_fetch"):
                if not _urls(args):
                    raise RuntimeError("web_fetch needs at least one URL in 'urls'")
                text = run_with_fallback(FETCH, args)
            elif name in ("research", "web_research"):
                if not PARALLEL_KEY:
                    raise RuntimeError("web_research needs a Parallel API key")
                text = _call_bounded(parallel_research, args, max(10, DEADLINE - 3))
            else:
                raise RuntimeError(f"unknown tool {name}")
            return {"content": [{"type": "text", "text": trim(text, MAX_CHARS)}], "isError": False}
        except Exception as e:                  # noqa: BLE001
            note = ("Web tool error: " + (str(e) or type(e).__name__) +
                    "\n(Do not repeat the same call. Either try ONE differently-worded query, or answer now "
                    "from your own knowledge and say that the live lookup failed.)")
            return {"content": [{"type": "text", "text": note}], "isError": True}
    raise KeyError(method)


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        msgs = msg if isinstance(msg, list) else [msg]
        for m in msgs:
            if not isinstance(m, dict):
                continue
            try:
                res = handle(m)
                if res is None:
                    continue
                out = {"jsonrpc": "2.0", "id": m.get("id"), "result": res}
            except KeyError:
                out = {"jsonrpc": "2.0", "id": m.get("id"),
                       "error": {"code": -32601, "message": f"Method not found: {m.get('method')}"}}
            except Exception as e:              # noqa: BLE001
                out = {"jsonrpc": "2.0", "id": m.get("id"), "error": {"code": -32603, "message": str(e)}}
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


def patch_webui(index_path):
    try:
        with open(index_path, encoding="utf-8") as f:
            html = f.read()
        tag = "<script>" + TOGGLE_JS + "</script>\n"
        if "</head>" in html:
            html = html.replace("</head>", tag + "</head>", 1)
        elif "<body" in html:
            html = html.replace("<body", tag + "<body", 1)
        else:
            html = tag + html
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(html)
        return True
    except OSError:
        return False

def ensure_webui(cfg):
    """Copy the official chat UI (prepared by Cell 1, or downloaded now) and add the Allow-tool-calls switch."""
    src = cfg.get("webui_src") or "/content/webui_src"
    try:
        if not os.path.isfile(os.path.join(src, "index.html")):
            tag = cfg.get("ui_tag") or cfg.get("tag")
            print(f"\u23f3 Downloading the chat UI ({tag})...")
            r = requests.get(f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-ui.tar.gz", timeout=180)
            r.raise_for_status()
            with open("/content/webui.tar.gz", "wb") as f:
                f.write(r.content)
            extract_ui("/content/webui.tar.gz", src)
        shutil.rmtree(WEBUI_DIR, ignore_errors=True)
        shutil.copytree(src, WEBUI_DIR)
        if patch_webui(os.path.join(WEBUI_DIR, "index.html")):
            print("\u2705 Chat UI ready (with the Allow tool calls switch)")
        else:
            print("\u26a0\ufe0f Chat UI ready, but the Allow tool calls switch could not be added (the UI asks per tool call instead).")
        return WEBUI_DIR
    except Exception as e:                      # noqa: BLE001
        raise RuntimeError(f"Could not prepare the chat UI ({e}). Check your internet connection and run Cell 2 again.") from e

# ---------------- system prompt (identity + web workflow) ----------------
def build_system_message():
    if COMPLETION_MODE:
        return ""
    parts = [PROFILE["IDENTITY"]]
    if WEB_BACKEND != "off":
        guide = ("WEB TOOLS: you can call web_search (short keyword query, 3-8 words) and web_fetch (read specific URLs). "
                 "Use them for anything recent, factual or uncertain. Workflow: search, then fetch the 1-3 most relevant pages "
                 "if the excerpts are not enough, then WRITE THE ANSWER. Make at most about 6 tool calls for one question, never "
                 "repeat an identical call, and ALWAYS finish with a complete written answer that cites the URLs you used - "
                 "never stop right after a tool result. If a tool returns an error or times out, say so briefly and continue "
                 "with what you know, or try one differently-worded query.")
        if PKEY and WEB_BACKEND == "parallel":
            guide += " web_research is slow and uses credits: only for broad questions that need many sources."
        parts.append(guide)
    return "\n\n".join(parts)

# ---------------- parse the form ----------------
_m = re.match(r"\d+", CONTEXT_WINDOW.strip())
TARGET_CONTEXT = int(_m.group()) if _m else PROFILE["CTX_LADDER"][0]      # "Max ..." -> the top of the ladder
KV_PREF = KV_CACHE.split()[0].lower()
if KV_PREF not in ("auto", "f16", "q8_0", "q4_0"):
    KV_PREF = "auto"
REASONING_KEYS = {"max": "xhigh", "high": "high", "medium": "medium", "low": "low"}
REASONING_STRENGTHS = {"max": 512, "high": 256, "medium": 32, "low": 8}
REASONING_KEY = REASONING.split()[0].lower()
if REASONING_KEY not in REASONING_KEYS:
    REASONING_KEY = "max"
REASONING_EFFORT = REASONING_KEYS[REASONING_KEY]
REASONING_STRENGTH = REASONING_STRENGTHS[REASONING_KEY]
WEB_BACKEND = {"parallel": "parallel", "exa": "exa", "duckduckgo": "duckduckgo"}.get(WEB_SEARCH.split()[0].lower(), "off")
LINK_MODE = PUBLIC_LINK.split()[0].lower()
if LINK_MODE not in ("cloudflare", "off"):
    LINK_MODE = "cloudflare"

# Meta's recommended sampling is the same for every reasoning strength (no mode override)
TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 64, 0.0

if not os.path.exists(CONFIG):
    raise RuntimeError("Run Cell 1 first.")
cfg = json.load(open(CONFIG))
BIN, MODEL_PATH, CF, QUANT = cfg["bin"], cfg["model"], cfg["cloudflared"], cfg["quant"]
for _p in (BIN, MODEL_PATH):
    if not os.path.exists(_p):
        raise RuntimeError(f"Missing {_p}. Run Cell 1 again.")
if LINK_MODE == "cloudflare" and not os.path.exists(CF):
    raise RuntimeError("cloudflared is missing. Run Cell 1 again (or set PUBLIC_LINK to Off).")

PKEY = secret("PARALLEL_API_KEY", PARALLEL_API_KEY) if WEB_BACKEND != "off" else ""
EKEY = secret("EXA_API_KEY", EXA_API_KEY) if WEB_BACKEND != "off" else ""

# ---------------- model facts (from the GGUF itself) ----------------
try:
    META = read_gguf_meta(MODEL_PATH)
except Exception as _e:                         # noqa: BLE001
    print(f"\u26a0\ufe0f Could not read the GGUF header ({_e}); using built-in model facts.")
    META = {}
N_LAYER, N_KV_HEAD, HEAD_DIM, CTX_TRAIN = model_dims(META, PROFILE)
N_GLOBAL, N_SWA = kv_layout(N_LAYER, PROFILE)   # Muse: 13 global + 39 sliding-window layers
DIMS = (N_GLOBAL, N_SWA, N_KV_HEAD, HEAD_DIM)
SWA_WINDOW = int(PROFILE.get("SWA_WINDOW", 0) or 0)
SWA_UBATCH = int(PROFILE.get("SWA_UBATCH", 512) or 512)
MODEL_MIB = os.path.getsize(MODEL_PATH) / MiB
ALIAS = f"{PROFILE['NAME']}-{QUANT}"

# ---------------- vision (image/video input through the mmproj file) ----------------
MMPROJ = cfg.get("mmproj", "")
VISION_STATE = "off"                            # "gpu" -> "cpu" -> "off": degraded automatically if it fails
if globals().get("VISION", False) and MMPROJ and os.path.exists(MMPROJ):
    VISION_STATE = "gpu"
elif globals().get("VISION", False):
    print("\u26a0\ufe0f Vision was requested but the image encoder file is missing - re-run Cell 1 with DOWNLOAD_VISION ticked. Continuing text-only.")
if VISION_STATE == "gpu" and MMPROJ and re.search(r"(?<![A-Za-z0-9_])F16(?![A-Za-z0-9_])", os.path.basename(MMPROJ), re.I):
    # AtomicChat's model card warns the F16 projector can repeat characters when offloaded on CUDA;
    # it works on the CPU, so start F16 there. Q4_K_M / Q8_0 / BF16 stay on the GPU.
    VISION_STATE = "cpu"
    print("\u2139\ufe0f F16 vision encoder: running on the CPU (AtomicChat reports CUDA F16 can repeat characters).")

# ---------------- chat template ----------------
def prepare_template():
    emb = META.get("tokenizer.chat_template", "") or ""
    style = PROFILE["TEMPLATE_STYLE"]
    if style == "muse" and WEB_BACKEND != "off" and USE_BUNDLED_TEMPLATE:
        with open(TEMPLATE_FILE, "w", encoding="utf-8") as f:
            f.write(MUSE_TOOL_TEMPLATE)
        return True, ("bundled Muse Glimmer 1.5 ATEM tool template (Meta preamble/date + numeric reasoning strength; "
                      "non-lazy grammar so tool calls are valid even as the first message of a turn)")
    note = "the model's own native Meta template"
    if style == "muse":
        if WEB_BACKEND != "off":
            note += " (Muse Spark parser; note: llama.cpp b13544 lazy-grammar caveat for first-message tool calls)"
        else:
            note += " (Muse Spark parser; no tools attached, commentary enabled)"
    if not emb:
        note += " - WARNING: the GGUF carries no chat template, llama.cpp will fall back to ChatML"
    return False, note

USE_TEMPLATE_FILE, TEMPLATE_NOTE = prepare_template()

# ---------------- web tools (stdio MCP server) ----------------
def write_mcp_config(ctx):
    open(WEB_SCRIPT, "w").write(WEB_MCP_SOURCE)
    env = {"WEB_BACKEND": WEB_BACKEND, "WEB_FALLBACK": "1" if AUTO_FALLBACK else "0",
           "PARALLEL_API_KEY": PKEY, "EXA_API_KEY": EKEY, "PYTHONIOENCODING": "utf-8",
           "WEB_MAX_CHARS": str(tool_cap_chars(ctx)), "WEB_DEADLINE": "80"}
    json.dump({"mcpServers": {"web": {"command": sys.executable, "args": ["-u", WEB_SCRIPT],
                                      "env": env, "timeout_ms": 120000}}}, open(MCP_CONFIG, "w"))
    return env

def probe_web(env):
    print(f"\u23f3 Testing web search ({WEB_BACKEND})...", flush=True)
    try:
        probe = "\n".join(json.dumps(m) for m in [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "search", "arguments": {"query": "llama.cpp github"}}}]) + "\n"
        out = subprocess.run([sys.executable, "-u", WEB_SCRIPT], input=probe, capture_output=True, text=True,
                             timeout=120, env=dict(os.environ, **env)).stdout
        res = [json.loads(l) for l in out.splitlines() if l.strip().startswith("{")]
        r2 = next((r for r in res if r.get("id") == 2), {}).get("result", {})
        if r2 and not r2.get("isError"):
            txt = r2["content"][0]["text"]
            print("\u2705" + (f"  (note: {txt.splitlines()[0][1:-1]})" if txt.startswith("[results from") else ""))
        else:
            msg = (r2.get("content") or [{"text": "no reply"}])[0]["text"].splitlines()[0]
            print(f"\u26a0\ufe0f {msg[:300]}\n   The tools stay enabled and retry on every call.")
    except Exception as e:                      # noqa: BLE001
        print(f"\u26a0\ufe0f test failed ({e}); the tools stay enabled and retry on every call.")

# ---------------- model server ----------------
OPTIONAL_FLAGS = {"--fit", "--cache-ram", "--keep", "--sse-ping-interval", "--cors-origins", "--repeat-penalty",
                  "--min-p", "--reasoning-effort", "--context-shift", "--chat-template-file", "--ui-config",
                  "--presence-penalty", "--rope-scaling", "--rope-scale", "--yarn-orig-ctx", "--top-k",
                  "--top-p", "--temp", "--image-max-tokens"}
DROPPED = set()          # optional flags this llama.cpp build rejected (learned at runtime)
TEMPLATE_OK = [True]

def pkill(name):
    subprocess.run(["pkill", "-x", name], stderr=subprocess.DEVNULL)

def pkill_wait(name, timeout=5.0):
    """Stop leftover processes and continue the moment they are gone (no fixed sleep)."""
    pkill(name)
    t = time.time()
    while time.time() - t < timeout:
        if subprocess.run(["pgrep", "-x", name], capture_output=True).returncode != 0:
            return
        time.sleep(0.1)

def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()

def server_command(ctx, kv):
    ui_config = json.dumps({"systemMessage": SYSTEM_MSG, "agenticMaxTurns": 100, "max_tokens": MAX_TOKENS,
                            "showThoughtInProgress": True})
    cmd = [BIN, "-m", MODEL_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--alias", ALIAS,
           "-ngl", "99", "-c", str(ctx), "--parallel", "1", "-fa", "on", "-ctk", kv, "-ctv", kv, "--jinja"]
    def opt(flag, *vals):
        if flag not in DROPPED:
            cmd.extend([flag] + [str(v) for v in vals])
    opt("--fit", "off")
    opt("--cache-ram", 2048)
    if PROFILE.get("CONTEXT_SHIFT", False):       # hybrid SWA models: disabled
        opt("--context-shift")
        opt("--keep", KEEP_TOKENS)
    opt("--sse-ping-interval", 10)
    opt("--cors-origins", "*")                  # MCP tools default CORS to localhost-only; the tunnel/iframe origins differ
    if USE_TEMPLATE_FILE and TEMPLATE_OK[0]:
        opt("--chat-template-file", TEMPLATE_FILE)
    opt("--ui-config", ui_config)
    opt("--temp", TEMP); opt("--top-p", TOP_P); opt("--top-k", TOP_K); opt("--min-p", MIN_P)
    opt("--repeat-penalty", REPEAT_PENALTY)
    if PRESENCE_PENALTY > 0:
        opt("--presence-penalty", PRESENCE_PENALTY)
    opt("--reasoning-effort", REASONING_EFFORT)
    y = yarn_args(ctx, PROFILE["YARN_BASE"])
    for i in range(0, len(y), 2):
        opt(y[i], y[i + 1])
    if VISION_STATE != "off":
        cmd += ["--mmproj", MMPROJ]
        if VISION_STATE == "cpu":
            cmd += ["--no-mmproj-offload"]
        opt("--image-max-tokens", IMAGE_MAX_TOKENS)
    if WEB_BACKEND != "off":
        cmd += ["--mcp-servers-config", MCP_CONFIG]
    cmd += ["--path", WEBUI_DIR]
    return cmd

def start_server(ctx, kv):
    if WEB_BACKEND != "off":
        write_mcp_config(ctx)
    return subprocess.Popen(server_command(ctx, kv), stdout=open(LOG, "w"), stderr=subprocess.STDOUT)

def wait_ready(proc, timeout=600):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return False
        try:
            if LOCAL.get(f"http://127.0.0.1:{PORT}/health", timeout=3).status_code == 200:
                time.sleep(0.5)
                return proc.poll() is None
        except requests.RequestException:
            pass
        time.sleep(0.5)          # poll twice a second: the model is ready the moment /health answers
    return False

def log_text():
    try:
        return open(LOG, errors="replace").read()
    except OSError:
        return ""

def unknown_flag():
    for line in log_text().splitlines():
        l = line.lower()
        if "invalid argument" in l or "error while handling argument" in l or "unknown argument" in l:
            m = re.search(r"(--?[a-z][a-z0-9-]*)", line)
            if m:
                return m.group(1)
    return ""

def fail_reason():
    log = log_text().lower()
    if any(s in log for s in ("out of memory", "cudamalloc failed", "failed to allocate", "unable to allocate",
                              "cuda error: out of memory", "alloc failed")):
        return "out of memory"
    if "unknown model architecture" in log:
        return "model architecture not supported by this llama.cpp build"
    if "couldn't bind" in log or "address already in use" in log:
        return "port busy"
    if unknown_flag():
        return "bad argument: " + unknown_flag()
    for line in log.splitlines():
        if "template" in line and any(w in line for w in ("error", "failed", "exception", "invalid", "unable")):
            return "chat template error"
    for line in log.splitlines():
        if any(w in line for w in ("mmproj", "clip_", "clip:", "mtmd")) and any(w in line for w in ("error", "failed", "unable", "cannot")):
            return "vision (mmproj) error"
    if "flash" in log and ("not supported" in log or "requires" in log):
        return "flash-attention / KV-quantization problem"
    if "failed to load model" in log or "error loading model" in log:
        return "model failed to load"
    if "no space left on device" in log:
        return "out of memory"
    return "see log"

def fully_on_gpu():
    m = re.search(r"offloaded (\d+)/(\d+) layers to gpu", log_text().lower())
    return m is None or m.group(1) == m.group(2)

def mem_label(kv):
    return {"q8_0": "8-bit chat memory", "q4_0": "4-bit chat memory"}.get(kv, "16-bit chat memory")

def vision_gpu_mib():
    """GPU memory used by the vision encoder when offloaded: weights (mmproj file size) + compute buffer."""
    if VISION_STATE != "gpu" or not MMPROJ or not os.path.exists(MMPROJ):
        return 0.0
    return os.path.getsize(MMPROJ) / MiB + PROFILE.get("VISION_COMPUTE_MIB", 0)

FIT_INFO = None
def probe_fit_params(ctx, kv="f16"):
    """Measure the text model's GPU model/context/compute memory with the prebuilt's llama-fit-params
    (metadata-only: it does not allocate the model weights). Returns (model_mib, context_mib, compute_mib) or None."""
    fit_bin = os.path.join(os.path.dirname(BIN), "llama-fit-params")
    if not os.path.exists(fit_bin):
        return None
    cmd = [fit_bin, "-m", MODEL_PATH, "-c", str(int(ctx)), "-ngl", "99", "-np", "1",
           "-b", "2048", "-ub", str(int(PROFILE.get("SWA_UBATCH", 512))),
           "-ctk", kv, "-ctv", kv, "-fa", "on", "--fit-print", "on"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return None
        vals = parse_fit_params((p.stdout or "") + "\n" + (p.stderr or ""))
        if vals:
            return vals["model"], vals["context"], vals["compute"]
    except Exception:                           # noqa: BLE001
        pass
    return None

def try_launch(ctx, kv):
    """Start the server for one (context, kv) choice, repairing recoverable start-up problems on the way."""
    global PORT, VISION_STATE
    for _ in range(8):
        proc = start_server(ctx, kv)
        if wait_ready(proc):
            return proc, ""
        reason = fail_reason()
        stop(proc)
        if reason.startswith("bad argument"):
            flag = reason.split(": ", 1)[1]
            if flag in OPTIONAL_FLAGS and flag not in DROPPED:
                DROPPED.add(flag)
                print(f"\n   (this llama.cpp build does not know {flag} - continuing without it) ", end="", flush=True)
                continue
        if reason == "port busy":
            PORT = free_port(PORT + 1)
            print(f"\n   (port was busy, switching to {PORT}) ", end="", flush=True)
            continue
        if reason == "vision (mmproj) error" and VISION_STATE != "off":
            VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
            print(f"\n   (the image encoder failed - continuing with {'the encoder on the CPU' if VISION_STATE == 'cpu' else 'vision OFF, text only'}) ", end="", flush=True)
            continue
        if reason == "chat template error" and USE_TEMPLATE_FILE and TEMPLATE_OK[0]:
            TEMPLATE_OK[0] = False
            print("\n   (the bundled chat template was rejected - using the model's own template) ", end="", flush=True)
            continue
        return None, reason
    return None, "too many start-up retries"

def launch_best(target):
    """launch_best_once(), but if nothing fits with the image encoder on the GPU, move it to the CPU / drop it."""
    global VISION_STATE
    while True:
        try:
            return launch_best_once(target)
        except RuntimeError:
            if VISION_STATE == "off":
                raise
            VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
            print("   Nothing fit with the image encoder on the GPU - trying again with " +
                  ("the encoder on the CPU." if VISION_STATE == "cpu" else "vision OFF (text only)."))

def launch_best_once(target):
    global FIT_INFO
    used0, total = gpu_mem()
    # Subtract at most 1 GiB of "already used" memory: right after a crash the old process may still show up in
    # nvidia-smi for a moment. If something really does hog the GPU, the load fails and the next step is tried.
    avail = (total - min(used0 or 0, 1024)) if total else 15000
    probe_ctx = max(PROFILE["CTX_LADDER"][-1], min(int(target or 0), PROFILE["CTX_LADDER"][0], 131072))
    if FIT_INFO is None:
        fit = probe_fit_params(probe_ctx, "f16")
        FIT_INFO = fit if fit else ()
        if fit:
            print(f"   measured with llama-fit-params at {probe_ctx:,} tokens: model {fit[0]} MiB, text compute {fit[2]} MiB")
    model_mib = MODEL_MIB
    kv_scale = 1.0
    text_overhead_mib = PROFILE["OVERHEAD_MIB"]
    if FIT_INFO:
        f_model, f_ctx, f_compute = FIT_INFO
        if f_model > 0:
            model_mib = float(f_model)
        pred = kv_mib(probe_ctx, "f16", DIMS, swa_cache_cells(probe_ctx, SWA_WINDOW, SWA_UBATCH))
        if f_ctx > 0 and pred > 0:
            kv_scale = max(0.5, min(2.0, f_ctx / pred))
        text_overhead_mib = f_compute + PROFILE.get("DRIVER_MIB", 0)
    overhead = text_overhead_mib + vision_gpu_mib()
    cands = plan_candidates(model_mib, avail, PROFILE["CTX_LADDER"], target, KV_PREF, DIMS,
                            overhead, MIN_FREE_MIB, auto_order=PROFILE.get("KV_AUTO_ORDER"),
                            swa_window=SWA_WINDOW, swa_ubatch=SWA_UBATCH, kv_scale=kv_scale)
    min_ctx = PROFILE["CTX_LADDER"][-1]
    if not cands:
        cands = [(min_ctx, "q4_0")]
    swa_cells_min = swa_cache_cells(min_ctx, SWA_WINDOW, SWA_UBATCH)
    floor = model_mib + overhead + MIN_FREE_MIB + kv_mib(min_ctx, "q4_0", DIMS, swa_cells_min, kv_scale=kv_scale)
    if total and floor > avail:
        raise RuntimeError(
            f"This model file ({model_mib/1024:.1f} GiB) is too large for the {avail/1024:.1f} GiB GPU: even a "
            f"{min_ctx:,}-token window would not fit. In Cell 1 pick a smaller quant, the Q4_K_M vision encoder, or turn Vision off, run Cell 1 again, then this cell.")
    print(f"   plan: model {model_mib/1024:.1f} GiB + chat memory ({N_GLOBAL} global + {N_SWA} SWA layers, "
          f"fixed {swa_cache_cells(min_ctx, SWA_WINDOW, SWA_UBATCH):,}-cell SWA cache) + {overhead:.0f} MiB working space"
          f"{' (incl. the image encoder)' if VISION_STATE == 'gpu' else ''} on a {avail/1024:.1f} GiB GPU")
    for ctx, kv in cands[:12]:
        extra = f", YaRN \u00d7{ctx / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and ctx > PROFILE["YARN_BASE"] else ""
        print(f"   trying {ctx:>7,} tokens ({mem_label(kv)}{extra}) ... ", end="", flush=True)
        proc, reason = try_launch(ctx, kv)
        if proc is not None and not fully_on_gpu():
            stop(proc); proc, reason = None, "model did not fully fit on the GPU"
        if proc is not None:
            used, tot = gpu_mem()
            if used is not None and tot - used < MIN_FREE_MIB:
                stop(proc); proc, reason = None, f"fits, but only {tot-used} MiB GPU memory left (unsafe for long chats)"
        if proc is not None:
            print("\u2705")
            return proc, ctx, kv
        print(f"\u274c ({reason})")
        if reason.startswith("bad argument") or reason in ("model failed to load", "chat template error",
                "model architecture not supported by this llama.cpp build", "vision (mmproj) error"):
            break
        time.sleep(3)
    print(log_text()[-3000:])
    raise RuntimeError("Could not start the model - see the log above.")

# ---------------- vision self-test ----------------
def vision_test():
    """Send a tiny solid-red PNG and ask for its colour. -> (server_ok, answer_text_or_error)."""
    import base64
    b64 = base64.b64encode(make_png_solid(128, 128, (220, 20, 20))).decode()
    try:
        r = LOCAL.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=300, json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                {"type": "text", "text": "What is the main colour of this image? Answer with one word."}]}],
            "max_tokens": 512, "temperature": 0, "reasoning_effort": "low"})
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:160]}"
        return True, (r.json()["choices"][0]["message"].get("content") or "").strip()
    except Exception as e:                      # noqa: BLE001
        return False, str(e)[:160]

# ---------------- self tests (non-fatal) ----------------
def smoke_test(ctx):
    base = f"http://127.0.0.1:{PORT}"
    try:
        p = LOCAL.get(base + "/props", timeout=10).json()
        n_ctx = (p.get("default_generation_settings") or {}).get("n_ctx")
        if n_ctx:
            print(f"   server reports a {n_ctx:,}-token window" + ("" if n_ctx >= ctx else f" (asked for {ctx:,})"))
    except Exception as e:                      # noqa: BLE001
        print(f"   (could not read /props: {str(e)[:80]})")
    if WEB_BACKEND != "off":
        try:
            names = [t.get("tool") or t.get("name") for t in LOCAL.get(base + "/tools", timeout=15).json()]
            web = [n for n in names if n and n.startswith("web_")]
            print(("   \u2705 web tools exposed to the model: " + ", ".join(sorted(web))) if web else
                  "   \u26a0\ufe0f the server lists no web_* tools - see /content/llama-server.log")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f could not list tools: {str(e)[:100]}")
    try:
        t0 = time.time()
        r = LOCAL.post(base + "/v1/chat/completions", timeout=240, json={
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 256, "temperature": 0, "reasoning_effort": "low"})
        r.raise_for_status()
        u = r.json().get("usage", {})
        print(f"   \u2705 generation works ({u.get('completion_tokens', '?')} tokens in {time.time()-t0:.1f} s)")
    except Exception as e:                      # noqa: BLE001
        print(f"   \u26a0\ufe0f test generation failed: {str(e)[:160]}")
        return
    if WEB_BACKEND != "off":
        try:
            tools = [{"type": "function", "function": {"name": "web_search", "description": "search the web",
                      "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
            r = LOCAL.post(base + "/v1/chat/completions", timeout=240, json={
                "messages": [{"role": "user", "content": "Find the newest llama.cpp release."}],
                "tools": tools, "tool_choice": "required", "max_tokens": 512, "temperature": 0,
                "reasoning_effort": "low"})
            r.raise_for_status()
            calls = (r.json()["choices"][0]["message"].get("tool_calls") or [])
            print("   \u2705 tool-call parsing works" if calls else
                  "   \u26a0\ufe0f the model answered without a parsed tool call in the self-test (usually still fine in chat)")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f tool-call self-test failed: {str(e)[:200]}")

# ---------------- public link ----------------
def tunnel_ready():
    try:
        return LOCAL.get(f"http://127.0.0.1:{METRICS_PORT}/ready", timeout=3).status_code == 200
    except requests.RequestException:
        return False

def url_answers(url):
    try:
        return requests.get(url + "/health", timeout=8).status_code == 200
    except requests.RequestException:
        return False

def start_cloudflare():
    pkill("cloudflared")
    time.sleep(1)
    for attempt in range(3):
        p = subprocess.Popen([CF, "tunnel", "--url", f"http://127.0.0.1:{PORT}",
                              "--protocol", "http2", "--no-autoupdate",
                              "--metrics", f"127.0.0.1:{METRICS_PORT}"],
                             stdout=open(TLOG, "w"), stderr=subprocess.STDOUT)
        url = None
        for _ in range(60):
            if p.poll() is not None:
                break
            try:
                found = [u for u in re.findall(r"https://[-a-z0-9]+\.trycloudflare\.com", open(TLOG).read())
                         if not u.startswith("https://api.")]
            except OSError:
                found = []
            if found:
                url = found[0]
                break
            time.sleep(1)
        if url:
            # The tunnel can be started while the model is still loading: as soon as cloudflared is
            # connected to the edge (metrics /ready) the address is valid, even if 127.0.0.1:PORT
            # does not answer /health yet. So do not burn the 3 attempts waiting for the model.
            for _ in range(15):   # give the edge a moment to register the route
                if p.poll() is not None:
                    break
                if url_answers(url):
                    return p, url
                if tunnel_ready():
                    time.sleep(1)
                    if p.poll() is None:
                        return p, url
                time.sleep(2)
            if p.poll() is None and tunnel_ready():
                return p, url
        stop(p)
        time.sleep(3)
    return None, None

def link_alive(handle):
    return handle is not None and handle.poll() is None and tunnel_ready()

def show_link(url, title):
    display(HTML(f'<div style="font-size:16px;margin:8px 0">{title} <b><a href="{url}" target="_blank">{url}</a></b></div>'))

def server_healthy():
    try:
        return LOCAL.get(f"http://127.0.0.1:{PORT}/health", timeout=8).status_code == 200
    except requests.RequestException:
        return False

# ================= main =================
def main():
    global PORT, METRICS_PORT, SYSTEM_MSG, VISION_STATE
    pkill_wait("llama-server")
    pkill_wait("cloudflared")
    PORT, METRICS_PORT = free_port(8090), free_port(20241)
    SYSTEM_MSG = build_system_message()
    ensure_webui(cfg)
    web_env = write_mcp_config(TARGET_CONTEXT) if WEB_BACKEND != "off" else {}

    # Both jobs are pure network waits: run them while the model loads instead of before/after it.
    def web_probe_job():
        if WEB_BACKEND != "off":
            probe_web(web_env)
    web_probe = threading.Thread(target=web_probe_job, daemon=True)
    web_probe.start()

    link = {}
    def link_job():
        try:
            link["handle"], link["url"] = start_cloudflare()
        except Exception as e:                  # noqa: BLE001
            print(f"\u26a0\ufe0f Public link setup failed: {str(e)[:160]}")
    link_thread = threading.Thread(target=link_job, daemon=True)
    if LINK_MODE != "off":
        link_thread.start()

    print(f"\u23f3 Loading {PROFILE['NAME']} {QUANT} - target: " +
          ("the largest context that fits" if CONTEXT_WINDOW.strip().lower().startswith("max") else f"{TARGET_CONTEXT:,} tokens") + "...")
    print(f"   chat template: {TEMPLATE_NOTE}")
    server, CTX, KV = launch_best(TARGET_CONTEXT)

    used, total = gpu_mem()
    think_txt = f"{REASONING.split()[0]} (reasoning effort: {REASONING_EFFORT}, strength {REASONING_STRENGTH})"
    yarn = f", YaRN \u00d7{CTX / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and CTX > PROFILE["YARN_BASE"] else ""
    print(f"\n\u2705 Model ready  |  model: {QUANT}  |  context: {CTX:,} tokens ({mem_label(KV)}{yarn}, hybrid SWA: {N_GLOBAL} global + {N_SWA} local layers)  |  reasoning: {think_txt}")
    if MODE_NOTE:
        print("   " + MODE_NOTE)
    if "Max" not in CONTEXT_WINDOW and CTX < TARGET_CONTEXT:
        print(f"   \u2139\ufe0f {TARGET_CONTEXT:,} didn't fit in GPU memory; using {CTX:,}.")
    if PROFILE["YARN_BASE"] and CTX > PROFILE["YARN_BASE"]:
        print(f"   \u2139\ufe0f Above {PROFILE['YARN_BASE']:,} tokens this model uses YaRN extension (quality at the far end of the window is slightly lower). "
              f"Pick {PROFILE['YARN_BASE']:,} in the form for the best quality.")
    web_txt = "OFF"
    if WEB_BACKEND != "off":
        web_txt = "ON \u00b7 " + WEB_BACKEND + (" + auto-fallback" if AUTO_FALLBACK else "")
    cap_txt = f"  |  one web result is capped at {tool_cap_chars(CTX):,} characters" if WEB_BACKEND != "off" else ""
    print(f"   web search: {web_txt}{cap_txt}  |  GPU memory: {used} / {total} MiB")
    while VISION_STATE != "off":
        print(f"\u23f3 Testing image input (vision on the {'GPU' if VISION_STATE == 'gpu' else 'CPU'})... ", end="", flush=True)
        ok, ans = vision_test()
        if ok:
            print(f"\u2705  the model sees images (test answer: \u201c{ans[:40]}\u201d)" +
                  ("" if "red" in ans.lower() else "  (unexpected answer - check with a real image)"))
            break
        print(f"\u26a0\ufe0f failed ({ans})")
        stop(server)
        VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
        print("   Restarting with " + ("the encoder on the CPU (slower image encoding)..." if VISION_STATE == "cpu" else "vision OFF (text only)..."))
        server, CTX, KV = launch_best(TARGET_CONTEXT)
    if globals().get("VISION", False) and VISION_STATE == "off":
        print("   \u2139\ufe0f Running text-only: image/video attachments will not work this session.")
    smoke_test(CTX)
    print()

    tunnel, public_url = None, None
    try:
        from google.colab import output
        # Colab's private new-tab links (*.prod.colab.dev) return 404 in modern browsers,
        # so only the in-notebook view is shown; use the public link for a full tab.
        if SHOW_INLINE:
            print("\U0001F4AC Chat inside the notebook (private, only you):")
            output.serve_kernel_port_as_iframe(PORT, height=850)
        if LINK_MODE != "off":
            if link_thread.is_alive():
                print(f"\u23f3 Waiting for the public link ({LINK_MODE})...")
            link_thread.join()
            tunnel, public_url = link.get("handle"), link.get("url")
            if public_url:
                show_link(public_url, "\U0001F30D Public link:")
                print("   (If it says it can't be reached, wait 30 s and refresh, or open it in an incognito window.)")
            else:
                print("\u26a0\ufe0f The public link didn't start yet - it keeps retrying below. The chat above works meanwhile.")

        print("\nHow to use: open a link \u2192 type your message. Long text/code (1,000+ lines) is fine: paste it or attach the file.")
        print("Images and short videos (MP4/MOV/WebM) can be attached with the + button; the vision encoder handles both.")
        if WEB_BACKEND != "off":
            print("Web search: use the \u201cAllow tool calls: ON / OFF\u201d switch inside the chat box, right after the + button, to control whether searches ask for permission (applies instantly, no reload).")
        print("Reasoning: Muse Glimmer 1.5 has native strengths low/medium/high/xhigh; the UI's Default uses this notebook's picker (xhigh = Max). Its Off option does not disable Muse reasoning - pick Low for shorter thinking.")
        print("Keep this cell running. Press \u25a0 (stop) to shut everything down.\n")

        start, last_report = time.time(), 0
        server_restarts = tunnel_restarts = bad_ticks = bad_health = 0
        while True:
            time.sleep(20)

            # 1) model server: restart on crash (smaller context if it ran out of memory) or if it stops answering
            crashed = server.poll() is not None
            if not crashed:
                bad_health = 0 if server_healthy() else bad_health + 1
            hung = bad_health >= 6                   # ~2 minutes without a single /health answer
            if crashed or hung:
                if server_restarts >= MAX_SERVER_RESTARTS:
                    print("\u274c Model server keeps failing. Last log lines:\n")
                    print(log_text()[-3000:])
                    break
                server_restarts += 1
                reason = "hung (no answer for ~2 min)" if hung else fail_reason()
                stop(server)
                target = CTX
                if reason == "out of memory":
                    smaller = [c for c in PROFILE["CTX_LADDER"] if c < CTX]
                    if smaller:
                        target = smaller[0]
                        print(f"\u26a0\ufe0f Ran out of GPU memory at {CTX:,} tokens - restarting with at most {target:,}.")
                print(f"\u26a0\ufe0f Model server stopped ({reason}) - restarting ({server_restarts}/{MAX_SERVER_RESTARTS})...")
                try:
                    server, CTX, KV = launch_best(target)
                    bad_health = 0
                    print("\u2705 Model server is back. Your chats are kept in your browser; just resend the last message.")
                except RuntimeError as e:
                    print(f"\u274c {e}")
                continue

            # 2) public link
            if LINK_MODE != "off":
                bad_ticks = 0 if link_alive(tunnel) else bad_ticks + 1
                if tunnel is None or bad_ticks >= 3:
                    tunnel_restarts += 1
                    print(f"\u26a0\ufe0f Public link dropped - reconnecting (#{tunnel_restarts})...")
                    stop(tunnel)
                    tunnel, new_url = start_cloudflare()
                    bad_ticks = 0
                    if new_url and new_url != public_url:
                        public_url = new_url
                        show_link(public_url, "\U0001F30D NEW public link (the old one no longer works):")
                    elif new_url:
                        print("\u2705 Public link reconnected (same address).")

            # 3) heartbeat every 10 min
            mins = int((time.time() - start) // 60)
            if mins - last_report >= 10:
                last_report = mins
                print(f"\u23f1 Up {mins} min | server restarts: {server_restarts} | link restarts: {tunnel_restarts}")
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        stop(tunnel)
        stop(server)
        print("Shut down.")

if __name__ == "__main__":
    main()
