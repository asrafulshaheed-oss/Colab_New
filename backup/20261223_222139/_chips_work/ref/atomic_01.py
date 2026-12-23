#@title 1️⃣ Setup — fetch llama.cpp and download Muse-Glimmer-1.5-30B (IQ3_XXS + vision encoder, ≈3 min first run) { display-mode: "form" }
MODEL_QUANT = "IQ3_XXS · 11.14 GB · default, higher 3-bit quality that still fits a 15 GB T4" #@param ["IQ3_XXS · 11.14 GB · default, higher 3-bit quality that still fits a 15 GB T4", "Q2_K · 10.69 GB · best all-round fit, more context room", "IQ2_XXS · 7.96 GB · smallest, most room for context", "IQ2_XS · 8.71 GB · small, extra context room", "IQ2_S · 9.13 GB · small, slightly better quality", "IQ2_M · 9.85 GB · AtomicChat's closest match to BF16 under 10 GB", "IQ3_S · 12.52 GB · higher quality, tighter fit, vision on CPU", "Q3_K_M · 13.68 GB · best quality that may still fit, very tight on T4"]
DOWNLOAD_VISION = True #@param {type:"boolean"}
MMPROJ_QUANT = "Q4_K_M · 1.66 GB · default, Unsloth projector, best fit on a T4" #@param ["Q4_K_M · 1.66 GB · default, Unsloth projector, best fit on a T4", "Q8_0 · 2.06 GB · Unsloth projector, sharper details, ~0.4 GB more", "BF16 · 3.85 GB · AtomicChat full-precision, ~2.2 GB more", "F16 · 3.85 GB · AtomicChat F16, vision on CPU, ~2.2 GB more"]
USE_DRIVE_CACHE = True #@param {type:"boolean"}
# MODEL_QUANT: AtomicChat ships pre-quantized Muse Glimmer 1.5 30B GGUFs — a plain download, no conversion.
#   This is the standard (non-abliterated) release, quantized from Meta's original BF16 weights.
#   IQ3_XXS (11.14 GB) is the default: a 3-bit importance-matrix quant whose measured Top-1 agreement (90.2%)
#   is clearly higher than Q2_K (86.9%), yet it still fits a free 15 GB T4 with the compact Q4_K_M vision
#   encoder (1.66 GB), KV cache and working memory — at a tighter context window (~128K). Q2_K (10.69 GB)
#   leaves more context room (~256K) and IQ2_M (9.85 GB) is AtomicChat's closest match to BF16 under 10 GB;
#   IQ2_XXS (7.96 GB) is smallest and leaves the most context room; IQ2_XS / IQ2_S are in between; IQ3_S /
#   Q3_K_M are higher quality but tighter (vision moves to CPU; Q3_K_M can be very tight on a T4). Larger
#   IQ4_XS / Q4_K_M / Q5_K_M / Q6_K / Q8_0 files work on bigger GPUs (edit the quant name in MODEL_QUANT; the
#   notebook auto-picks the matching file). Optional DFlash-2 drafter GGUFs are excluded automatically and are
#   not loaded. No LoRA or adapter is needed for this standard release.
# DOWNLOAD_VISION: also downloads a vision encoder (mmproj file) so you can attach images and short videos.
#   If the chosen quant/file is missing from a repo, the next-best available one is picked automatically.
# MMPROJ_QUANT: Q4_K_M (1.66 GB) and Q8_0 (2.06 GB) come from Unsloth's Muse-Glimmer-1.5-30B-GGUF and have the
#   same verified Muse Glimmer 1.5 vision architecture as AtomicChat's projector; BF16/F16 (3.85 GB) come from
#   AtomicChat's standard repo. AtomicChat ships only BF16/F16, which cannot sit beside IQ3_XXS in a 15 GB
#   T4's memory, so the default Q4_K_M projector is fetched cross-repo. AtomicChat's model card notes that the
#   F16 projector can repeat characters when offloaded on CUDA, so Cell 2 runs F16 on the CPU automatically.
#   Ignored when DOWNLOAD_VISION is off.
# USE_DRIVE_CACHE: mounts Google Drive and keeps a compiled server there, so a session that ever needs the slow
#   fallback build (only used when the official prebuilt binaries cannot run) reuses it instead of recompiling.
#
# Speed: llama.cpp is taken from the official prebuilt CUDA release of this exact tag (~15 s) instead of being
#   compiled (~15 min); if that build cannot run on the machine, the notebook compiles from source exactly as
#   before. The GGUF and the vision encoder download at the same time, through hf_xet (parallel chunks, all cores).
# Architecture: Muse Glimmer 1.5 (`muse-glimmer`) is a 52-layer dense hybrid-attention model — 39 layers attend to a
#   2,048-token sliding window and 13 layers attend to the full context (2 KV heads x 128 dims). Only those 13
#   global layers grow with context; the sliding-window cache is a fixed ~2,560-cell allocation (see PROFILE in Cell 2).

import os, sys, time, json, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor

SCRATCH = "/content"
QUANT     = MODEL_QUANT.split()[0]                     # e.g. "IQ3_XXS"
REPO_ID   = "AtomicChat/Muse-Glimmer-1.5-30B-GGUF"
FILENAME  = f"Muse-Glimmer-1.5-30B-{QUANT}.gguf"
MMPROJ_QUANT = MMPROJ_QUANT.split()[0]                 # e.g. "Q4_K_M"
PREFERENCE = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_S", "IQ3_XXS",
              "Q2_K", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"]   # auto-fallback order if the chosen quant is missing
MMPROJ_PREFERENCE = ["Q4_K_M", "Q8_0", "BF16", "F16"]
SIZE_GB   = {"IQ2_XXS": 7.955, "IQ2_XS": 8.714, "IQ2_S": 9.131, "IQ2_M": 9.845,
             "Q2_K": 10.687, "IQ3_XXS": 11.142, "IQ3_S": 12.524, "Q3_K_M": 13.681,
             "IQ4_XS": 15.218, "Q4_K_M": 16.935, "Q5_K_M": 19.811, "Q6_K": 22.867, "Q8_0": 29.613}
MMPROJ_SIZE_GB = {"Q4_K_M": 1.66, "Q8_0": 2.06, "BF16": 3.85, "F16": 3.85}   # for the progress display only
LLAMA_TAG = "b13544"                                   # pinned llama.cpp release (exists; verified), so upstream changes can't break this notebook
WITH_QUANTIZE = False

LLAMA_DIR    = "/content/llama.cpp"
SOURCE_BIN   = f"{LLAMA_DIR}/build/bin/llama-server"       # only used by the fallback source build
SOURCE_QBIN  = f"{LLAMA_DIR}/build/bin/llama-quantize"
PREBUILT_DIR = "/content/llama-prebuilt"                   # official prebuilt CUDA release: no compile
PREBUILT_BIN = f"{PREBUILT_DIR}/llama-server"
PREBUILT_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_URL   = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
TINY_URL     = "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf"
TINY_GGUF    = "/content/tiny-bench.gguf"                  # 1.2 MB: proves the prebuilt's GPU kernels really run
BIN_PATH     = SOURCE_BIN                                  # re-pointed at the prebuilt folder when that build is used
QBIN_PATH    = SOURCE_QBIN
STAMP     = f"{LLAMA_DIR}/build/atomic_muse_std_build_stamp.txt"
MODEL_DIR = "/content/models"
CF_PATH   = "/content/cloudflared"
CONFIG    = "/content/atomic_muse_std_config.json"
BUILD_LOG = "/content/build.log"
CF_LOG    = "/content/cf.log"
UI_LOG    = "/content/ui.log"
UI_TGZ    = "/content/llama-ui.tar.gz"
WEBUI_SRC = "/content/webui_src"
CACHE_DIR = "/content/drive/MyDrive/atomic_muse_std_cache"
os.environ["PATH"] += ":/usr/local/cuda/bin"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"   # hf_xet: every core + full bandwidth for the GGUF download
os.makedirs(MODEL_DIR, exist_ok=True)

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


# ======================= shared helpers (identical in both notebooks) =======================
import threading
SRC_LOCK = threading.Lock()
BUILD_STATE = {"done": threading.Event(), "ok": False, "err": ""}

def run(cmd, log, env=None, retries=1):
    for attempt in range(retries):
        with open(log, "a") as f:
            f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if p.returncode == 0:
            return
        if attempt + 1 < retries:
            time.sleep(5)
    tail = open(log, errors="replace").read()[-4000:]
    raise RuntimeError(f"Command failed: {' '.join(cmd)}\n\n{tail}")

def binary_ok(path):
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
        return out.returncode == 0
    except Exception:
        return False

def find_libcuda():
    """Path of the CUDA driver library (libcuda.so / libcuda.so.1), or '' if absent."""
    paths = []
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout or ""
        for line in out.splitlines():
            if "libcuda.so" in line and "=>" in line:
                paths.append(line.rsplit("=> ", 1)[-1].strip())
    except Exception:
        pass
    paths += ["/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1",
              "/usr/local/cuda/compat/libcuda.so.1",
              "/usr/local/cuda/lib64/stubs/libcuda.so",
              "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so"]
    for p in paths:
        if p and os.path.exists(p):
            return p
    return ""

def ensure_cuda_driver_link():
    """CMake's FindCUDAToolkit sometimes cannot see the driver library (CUDA::cuda_driver); a libcuda.so
    symlink next to the toolkit libs fixes that. No-op when CMake can already find it."""
    need = [d for d in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib")
            if os.path.isdir(d) and not os.path.exists(f"{d}/libcuda.so")]
    if not need:
        return ""
    drv = find_libcuda()
    if not drv:
        return ""
    for d in need:
        try:
            os.symlink(drv, f"{d}/libcuda.so")
            print(f"🔧 linked {drv} → {d}/libcuda.so (CUDA::cuda_driver fix)")
        except OSError:
            pass
    return drv

def extract_flat(tgz, dest, marker=None):
    """Unpack a release tarball into `dest`, dropping its single top-level folder.
    With `marker`, the folder that holds that file becomes the root (release layouts differ)."""
    import tarfile
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        with tarfile.open(tgz) as t:
            try:
                t.extractall(tmp, filter="data")
            except TypeError:                   # Python without extraction filters
                t.extractall(tmp)
        root = tmp
        if marker:
            best = 10**6
            for r, _dirs, files in os.walk(tmp):
                if marker in files:
                    depth = os.path.relpath(r, tmp).count(os.sep)
                    if depth < best:
                        best, root = depth, r
        else:
            entries = os.listdir(tmp)
            if len(entries) == 1 and os.path.isdir(os.path.join(tmp, entries[0])):
                root = os.path.join(tmp, entries[0])
        os.makedirs(dest, exist_ok=True)
        for name in os.listdir(root):
            src, dst = os.path.join(root, name), os.path.join(dest, name)
            if os.path.isdir(src) and not os.path.islink(src):
                shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
            else:
                if os.path.lexists(dst):
                    os.remove(dst)
                shutil.move(src, dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dest

def cuda_devices(bin_path, timeout=180):
    """(True, output) when this binary starts and sees at least one CUDA GPU."""
    try:
        p = subprocess.run([bin_path, "--list-devices"], capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        return bool(re.search(r"CUDA\d", out)), out
    except Exception as e:                      # noqa: BLE001
        return False, str(e)

def bench_ok():
    """Runs one real GPU kernel: proves this machine's driver can compile the prebuilt's PTX.
    (--list-devices only enumerates GPUs; it never loads a kernel, so it cannot catch a driver mismatch.)"""
    bench = os.path.join(PREBUILT_DIR, "llama-bench")
    if not os.path.exists(bench):
        return False
    if not (os.path.exists(TINY_GGUF) and os.path.getsize(TINY_GGUF) > 1_000_000):
        try:
            run(["wget", "-q", "--tries=2", "-T", "60", "-O", TINY_GGUF, TINY_URL], BUILD_LOG)
        except Exception:                       # noqa: BLE001
            try:                                # wget missing/blocked: fetch with Python instead
                import urllib.request
                urllib.request.urlretrieve(TINY_URL, TINY_GGUF)
            except Exception:                   # noqa: BLE001
                return False
    try:
        p = subprocess.run([bench, "-m", TINY_GGUF, "-ngl", "99", "-p", "8", "-n", "2", "-r", "1"],
                           capture_output=True, text=True, timeout=180)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode == 0 and re.search(r"\|\s*CUDA\d*\s*\|", out) is not None
    except Exception:                           # noqa: BLE001
        return False

def link_system_cuda():
    """Point the prebuilt build at the CUDA runtime already on the machine (saves a ~600 MB download)."""
    for name in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"):
        dst = os.path.join(PREBUILT_DIR, name)
        if os.path.lexists(dst):
            continue
        for d in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"):
            src = os.path.join(d, name)
            if os.path.exists(src):
                try:
                    os.symlink(src, dst)
                    break
                except OSError:
                    pass

def prebuilt_ready():
    """True if the official prebuilt CUDA build of this exact tag is unpacked and works on this GPU."""
    stamp = os.path.join(PREBUILT_DIR, ".stamp")
    if not (os.path.exists(PREBUILT_BIN) and os.path.exists(stamp)
            and open(stamp).read().strip() == f"{LLAMA_TAG} sm{ARCH}"):
        return False
    return cuda_devices(PREBUILT_BIN)[0]

def install_prebuilt():
    """Official prebuilt CUDA build of this exact tag: ~15 s instead of a ~15 min compile.
    It is verified on the GPU first; on any problem the caller falls back to the source build."""
    print("   (fetching the official prebuilt CUDA build - nothing to compile)")
    shutil.rmtree(PREBUILT_DIR, ignore_errors=True)
    os.makedirs(PREBUILT_DIR, exist_ok=True)
    tgz = "/content/llama-prebuilt.tar.gz"
    try:
        run(["wget", "-q", "--tries=2", "-T", "60", "-O", tgz, PREBUILT_URL], BUILD_LOG)
        extract_flat(tgz, PREBUILT_DIR, marker="llama-server")
        os.chmod(PREBUILT_BIN, 0o755)
    except Exception as e:                      # noqa: BLE001
        print(f"   (prebuilt build unavailable: {str(e)[:140]})")
        return False
    finally:
        try:
            os.remove(tgz)
        except OSError:
            pass
    # the release links libcudart/libcublas: reuse the CUDA runtime already on the machine, else take its own copy
    ok, out = cuda_devices(PREBUILT_BIN)
    if not ok:
        link_system_cuda()
        ok, out = cuda_devices(PREBUILT_BIN)
    used_own_cudart = False
    if ok and not bench_ok():
        # The system CUDA runtime loaded but could not run the kernels (e.g. an older 12.x libcudart
        # missing a symbol the 12.8 build needs): take the release's matching runtime once before giving up.
        print("   (system CUDA runtime did not run the kernels - adding the release's own CUDA runtime, ~600 MB)")
        try:
            run(["wget", "-q", "--tries=2", "-T", "60", "-O", tgz, CUDART_URL], BUILD_LOG)
            extract_flat(tgz, PREBUILT_DIR)
            used_own_cudart = True
        except Exception as e:                  # noqa: BLE001
            print(f"   (CUDA runtime download failed: {str(e)[:140]})")
        finally:
            try:
                os.remove(tgz)
            except OSError:
                pass
        ok, out = cuda_devices(PREBUILT_BIN)
    if not ok and not used_own_cudart:
        print("   (adding the release's own CUDA runtime libraries, ~600 MB)")
        try:
            run(["wget", "-q", "--tries=2", "-T", "60", "-O", tgz, CUDART_URL], BUILD_LOG)
            extract_flat(tgz, PREBUILT_DIR)
        except Exception as e:                  # noqa: BLE001
            print(f"   (CUDA runtime download failed: {str(e)[:140]})")
            return False
        finally:
            try:
                os.remove(tgz)
            except OSError:
                pass
        ok, out = cuda_devices(PREBUILT_BIN)
    if ok and bench_ok():
        open(os.path.join(PREBUILT_DIR, ".stamp"), "w").write(f"{LLAMA_TAG} sm{ARCH}")
        return True
    if ok:
        print("   (this GPU cannot run the prebuilt GPU kernels - using the source build)")
    else:
        print(f"   (the prebuilt build cannot use this GPU: {out.strip()[:160]})")
    return False

def ensure_llama_source():
    """Pinned llama.cpp checkout (needed by the compiler and, for Cyber-Quack, by convert_hf_to_gguf.py).
    Thread-safe and idempotent: never deletes a checkout that is already in use."""
    with SRC_LOCK:
        marker = f"{LLAMA_DIR}/.pinned_tag"
        ok = (os.path.exists(f"{LLAMA_DIR}/CMakeLists.txt") and os.path.exists(marker)
              and open(marker).read().strip() == LLAMA_TAG)
        if ok:
            return "already there"
        shutil.rmtree(LLAMA_DIR, ignore_errors=True)
        open(BUILD_LOG, "a").close()
        run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
             "https://github.com/ggml-org/llama.cpp", LLAMA_DIR], BUILD_LOG, retries=3)
        open(marker, "w").write(LLAMA_TAG)
        return "cloned"

def prepare_webui():
    """Download + unpack the official prebuilt chat UI of this exact release (no Node.js needed).
    Cell 2 patches a copy of it and serves it with --path, so the server build never depends on it."""
    if os.path.isfile(f"{WEBUI_SRC}/index.html"):
        return "already there"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-ui.tar.gz"
    run(["wget", "-q", "--tries=3", "-O", UI_TGZ, url], UI_LOG)
    extract_ui(UI_TGZ, WEBUI_SRC)
    return "downloaded"

def ui_job():
    """Chat UI inside the background pool; a failure is not fatal (Cell 2 can fetch it again)."""
    try:
        return prepare_webui()
    except Exception as e:                      # noqa: BLE001
        return f"will be fetched by Cell 2 ({str(e)[:80]})"

def build_jobs():
    """Compile jobs: all cores, capped at 4 so nvcc cannot exhaust Colab's RAM (~2 GB each)."""
    ram_gb = None
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(path).read().strip()
            if v.isdigit() and int(v) < (1 << 60):
                ram_gb = int(v) / 1e9
                break
        except OSError:
            pass
    if ram_gb is None:
        try:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        except (ValueError, OSError):
            ram_gb = 12.0
    return max(1, min(os.cpu_count() or 2, 4, int(ram_gb // 2)))

def build_server():
    """llama.cpp, fastest path first: local build -> Drive cache -> official prebuilt -> compile from source."""
    global BIN_PATH, QBIN_PATH
    want = f"{LLAMA_TAG} sm{ARCH}"
    BIN_PATH, QBIN_PATH = SOURCE_BIN, SOURCE_QBIN

    def good(path):
        return os.path.exists(path) and binary_ok(path)

    if good(SOURCE_BIN) and os.path.exists(STAMP) and open(STAMP).read().strip() == want:
        return "already built"
    if USE_CACHE:
        os.makedirs(os.path.dirname(SOURCE_BIN), exist_ok=True)
        if os.path.exists(CACHED_BIN):
            shutil.copy(CACHED_BIN, SOURCE_BIN); os.chmod(SOURCE_BIN, 0o755)
        if WITH_QUANTIZE and os.path.exists(CACHED_QUANT):
            shutil.copy(CACHED_QUANT, SOURCE_QBIN); os.chmod(SOURCE_QBIN, 0o755)
        if good(SOURCE_BIN) and (not WITH_QUANTIZE or good(SOURCE_QBIN)):
            open(STAMP, "w").write(want)
            return "restored from Drive cache"
    if prebuilt_ready():
        BIN_PATH, QBIN_PATH = PREBUILT_BIN, f"{PREBUILT_DIR}/llama-quantize"
        return "already there (official prebuilt build)"
    if install_prebuilt():
        BIN_PATH, QBIN_PATH = PREBUILT_BIN, f"{PREBUILT_DIR}/llama-quantize"
        return "official prebuilt build (no compile)"
    # ---- fallback: compile from source, only when the prebuilt build cannot run on this machine ----
    ensure_llama_source()
    env = dict(os.environ)
    drv = ensure_cuda_driver_link()
    # -DLLAMA_BUILD_UI=OFF: the chat UI is served from files (--path), so a UI download/embedding problem
    # can never break the compile.
    cmake_cmd = ["cmake", "-S", LLAMA_DIR, "-B", f"{LLAMA_DIR}/build",
                 "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={ARCH}",
                 "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF",
                 "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                 "-DCMAKE_BUILD_TYPE=Release"]
    try:
        run(cmake_cmd, BUILD_LOG, env=env)
    except RuntimeError as e:
        if not (drv and "cuda_driver" in str(e)):
            raise
        run(cmake_cmd + [f"-DCUDA_DRIVER_LIBRARY={drv}"], BUILD_LOG, env=env)
    targets = ["--target", "llama-server"] + (["--target", "llama-quantize"] if WITH_QUANTIZE else [])
    run(["cmake", "--build", f"{LLAMA_DIR}/build", "--config", "Release"] + targets +
        ["-j", str(build_jobs())], BUILD_LOG, env=env)
    if not binary_ok(SOURCE_BIN):
        raise RuntimeError(f"The server was built but does not start. See {BUILD_LOG}")
    if WITH_QUANTIZE and not binary_ok(SOURCE_QBIN):
        raise RuntimeError(f"llama-quantize was not built. See {BUILD_LOG}")
    open(STAMP, "w").write(want)
    if USE_CACHE:
        try:
            shutil.copy(SOURCE_BIN, CACHED_BIN)
            if WITH_QUANTIZE:
                shutil.copy(SOURCE_QBIN, CACHED_QUANT)
        except OSError as e:
            print(f"⚠️ could not save the build to Drive ({e}) - continuing")
    return "built from source"

def build_job():
    """build_server() + signal for the threads that need the binaries (quantize stage)."""
    try:
        res = build_server()
        BUILD_STATE["ok"] = True
        return res
    except BaseException as e:      # noqa: BLE001
        BUILD_STATE["err"] = str(e)[:500]
        raise
    finally:
        BUILD_STATE["done"].set()

def get_cloudflared():
    if os.path.exists(CF_PATH) and os.path.getsize(CF_PATH) > 1_000_000 and binary_ok(CF_PATH):
        return "already there"
    run(["wget", "-q", "--tries=3", "-O", CF_PATH,
         "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
        CF_LOG, retries=3)
    os.chmod(CF_PATH, 0o755)
    if os.path.getsize(CF_PATH) < 1_000_000 or not binary_ok(CF_PATH):
        os.remove(CF_PATH)
        raise RuntimeError("cloudflared download looks broken; run this cell again.")
    return "downloaded"

PIP_LOCK = threading.Lock()      # two pip processes at once can corrupt each other

def pip_install(pkgs):
    with PIP_LOCK:
        p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + pkgs,
                           capture_output=True, text=True)
    return p.returncode == 0, (p.stderr or p.stdout or "").strip()[-200:]

def ensure_fast_download():
    """hf_xet downloads the GGUF in parallel chunks (several times faster than the plain downloader).
    Must finish before huggingface_hub is imported: it picks its download backend at import time."""
    try:
        import importlib.util
        if importlib.util.find_spec("hf_xet") is not None:
            return True
        return pip_install(["hf_xet"])[0]
    except Exception:                           # noqa: BLE001
        return False

def get_web_deps():
    # DuckDuckGo search + page-to-text: used by the DuckDuckGo option and as automatic fallback
    ok, err = pip_install(["ddgs", "trafilatura"])
    return "installed" if ok else "skipped (pip failed; Parallel/Exa still work)"

def hf_token():
    try:
        from google.colab import userdata
        return (userdata.get("HF_TOKEN") or "").strip()
    except Exception:
        return ""

class Heartbeat(threading.Thread):
    """Prints a progress line every few seconds while a download/conversion runs."""
    def __init__(self, label, watch, is_dir, interval=10, total_bytes=0):
        super().__init__(daemon=True)
        self.label, self.watch, self.is_dir = label, watch, is_dir
        self.interval, self.total = interval, total_bytes
        self.t0 = time.time()
        self.stop_event = threading.Event()

    def _size(self):
        try:
            if self.is_dir:
                total = 0
                for root, _, files in os.walk(self.watch):
                    for name in files:
                        try:
                            total += os.path.getsize(os.path.join(root, name))
                        except OSError:
                            pass
                return total
            return os.path.getsize(self.watch) if os.path.exists(self.watch) else 0
        except OSError:
            return 0

    def run(self):
        while not self.stop_event.wait(self.interval):
            cur = self._size()
            el = int(time.time() - self.t0)
            msg = f"   [{self.label}] {el // 60}:{el % 60:02d} | {cur/1e9:5.1f} GB"
            if self.total:
                msg += f" / ~{self.total/1e9:.0f} GB"
            try:
                msg += f" | {shutil.disk_usage(SCRATCH).free/1e9:5.1f} GB free"
            except OSError:
                pass
            print(msg, flush=True)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)

def run_with_progress(cmd, log, label, watch_path, is_dir, interval):
    """Run a subprocess while printing progress (file/dir size + free disk) every `interval` s."""
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    hb = Heartbeat(label, watch_path, is_dir, interval)
    hb.start()
    try:
        while proc.poll() is None:
            time.sleep(1)
    finally:
        hb.stop()
    return proc.returncode

def gpu_check():
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total",
                                       "--format=csv,noheader"], text=True).strip().splitlines()[0]
        name, cap, vram = [x.strip() for x in gpu.split(",")]
        print(f"✅ GPU: {name} (sm_{cap.replace('.', '')}, {vram})")
        return cap.replace(".", "")
    except Exception:
        raise RuntimeError("❌ No GPU found. Runtime → Change runtime type → T4 GPU → Save, then run this cell again.")

def mount_drive():
    global USE_DRIVE_CACHE
    if USE_DRIVE_CACHE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            print("✅ Google Drive mounted (build cache)")
        except Exception as e:
            USE_DRIVE_CACHE = False
            print(f"⚠️ Could not mount Google Drive ({e}); continuing without the build cache.")
    return USE_DRIVE_CACHE

def wait_jobs(jobs, t0):
    last = -1
    while not all(j.done() for j in jobs.values()):
        time.sleep(5)
        mins = int((time.time() - t0) // 60)
        if mins != last:
            last = mins
            print(f"   {mins:>2} min | " + " | ".join(f"{k}: {'done' if j.done() else '…'}" for k, j in jobs.items()))
    errors = [f"[{k}] {j.exception()}" for k, j in jobs.items()
              if j.exception() is not None and k not in ("web tools", "chat UI")]
    if errors:
        raise RuntimeError("Setup failed — just run this cell again (finished parts are reused).\n\n" + "\n\n".join(errors))

# ======================= Muse-Glimmer-1.5-30B specific =======================
def download_mmproj(files, token):
    """Vision encoder (default cross-repo Q4_K_M ~1.7 GB). Never fatal: without it the model runs text-only."""
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import hf_hub_download, list_repo_files
    for repo_id, fname in mmproj_candidates(MMPROJ_QUANT):
        try:
            repo_files = files if (repo_id == REPO_ID and files) else list_repo_files(repo_id, token=token)
        except Exception as e:                  # noqa: BLE001
            print(f"⚠️ could not list {repo_id} for the vision encoder: {str(e)[:140]}")
            repo_files = []
        name = pick_mmproj(repo_files, fname, MMPROJ_PREFERENCE) if repo_files else fname
        if not name:
            continue
        if repo_id != REPO_ID:
            print(f"   vision encoder source: {repo_id}")
        if name != fname:
            print(f"   (no {fname} in {repo_id} — using {name})")
        for attempt in range(2):
            try:
                return hf_hub_download(repo_id, name, local_dir=MODEL_DIR, token=token)
            except Exception as e:              # noqa: BLE001
                print(f"⚠️ vision encoder download from {repo_id} attempt {attempt + 1}/2 failed: {str(e)[:160]}")
                time.sleep(5 * (attempt + 1))
    print("⚠️ Could not download the vision encoder - continuing text-only (re-run Cell 1 to retry).")
    return ""

def download_model():
    try:
        import huggingface_hub  # noqa
    except ImportError:
        pip_install(["huggingface_hub"])
    from huggingface_hub import hf_hub_download, list_repo_files
    token = hf_token() or None
    fname, quant_used = FILENAME, QUANT
    files = []
    try:
        files = list_repo_files(REPO_ID, token=token)
        picked = pick_gguf(files, QUANT, PREFERENCE, exact_name=FILENAME)
        if not picked:
            raise RuntimeError(f"No usable GGUF quant found in {REPO_ID}. Files:\n" + "\n".join(files))
        fname, quant_used = picked
        if fname != FILENAME:
            print(f"   (no {QUANT} file in the repo — using {fname})")
    except RuntimeError:
        raise
    except Exception as e:                      # noqa: BLE001
        print(f"   (could not list repo files: {e}; trying the standard file name)")
    for old in os.listdir(MODEL_DIR):           # free disk: other quants from earlier runs
        if old.endswith(".gguf") and old != os.path.basename(fname) and not old.startswith("mmproj"):
            try:
                os.remove(os.path.join(MODEL_DIR, old))
            except OSError:
                pass
    last = None
    with ThreadPoolExecutor(max_workers=2) as ex:   # the vision encoder downloads while the model does
        mmproj = ex.submit(download_mmproj, files, token)
        for attempt in range(4):
            try:
                path = hf_hub_download(REPO_ID, fname, local_dir=MODEL_DIR, token=token)
                return path, quant_used, mmproj.result()
            except Exception as e:              # noqa: BLE001
                last = e
                print(f"⚠️ download attempt {attempt + 1}/4 failed: {str(e)[:200]}")
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"Download of {fname} failed after 4 tries: {last}")

def download_job():
    total_gb = SIZE_GB.get(QUANT, 11.14) + (MMPROJ_SIZE_GB.get(MMPROJ_QUANT, 1.66) if DOWNLOAD_VISION else 0.0)
    hb = Heartbeat("download", MODEL_DIR, True, 15, int(total_gb * 1e9))
    hb.start()
    try:
        return download_model()
    finally:
        hb.stop()

def main():
    global ARCH, USE_CACHE, CACHED_BIN, CACHED_QUANT, BIN_PATH, QBIN_PATH
    fast = threading.Thread(target=ensure_fast_download, daemon=True)   # overlaps with the Drive mount
    fast.start()
    mount_drive()
    USE_CACHE = USE_DRIVE_CACHE
    ARCH = gpu_check()
    fast.join(timeout=180)
    free_gb = shutil.disk_usage(SCRATCH).free / 1e9
    if free_gb < 25:
        print(f"⚠️ Only {free_gb:.0f} GB of disk free; the model + vision encoder + build need ~20 GB.")
    if USE_CACHE:
        os.makedirs(CACHE_DIR, exist_ok=True)
    CACHED_BIN   = f"{CACHE_DIR}/llama-server-{LLAMA_TAG}-sm{ARCH}"
    CACHED_QUANT = f"{CACHE_DIR}/llama-quantize-{LLAMA_TAG}-sm{ARCH}"

    t0 = time.time()
    print(f"⏳ Setting up llama.cpp {LLAMA_TAG} and downloading {REPO_ID} ({QUANT}) at the same time...")
    with ThreadPoolExecutor(max_workers=5) as ex:
        jobs = {"build": ex.submit(build_job), "download": ex.submit(download_job),
                "tunnel tool": ex.submit(get_cloudflared), "web tools": ex.submit(get_web_deps),
                "chat UI": ex.submit(ui_job)}
        wait_jobs(jobs, t0)
    build_status = jobs["build"].result()
    model_path, quant_used, mmproj_path = jobs["download"].result()
    cf_status = jobs["tunnel tool"].result()
    web_status = jobs["web tools"].result()
    ui_status = jobs["chat UI"].result()

    cfg = {"model": model_path, "quant": quant_used, "bin": BIN_PATH, "cloudflared": CF_PATH,
           "tag": LLAMA_TAG, "ui_tag": LLAMA_TAG, "webui_src": WEBUI_SRC, "mmproj": mmproj_path}
    json.dump(cfg, open(CONFIG, "w"))
    print(f"\n✅ Server:      {build_status} (llama.cpp {LLAMA_TAG})")
    print(f"✅ Model:       {os.path.basename(model_path)} ({os.path.getsize(model_path)/1e9:.1f} GB, {quant_used})")
    print("✅ Vision:      " + (f"{os.path.basename(mmproj_path)} ({os.path.getsize(mmproj_path)/1e9:.2f} GB)" if mmproj_path else "not downloaded (text-only)"))
    print(f"✅ Tunnel tool: {cf_status}")
    print(f"✅ Web tools:   {web_status}")
    print(f"✅ Chat UI:     {ui_status}")
    print(f"⏱  {int(time.time() - t0)//60} min {int(time.time() - t0)%60} s.  👉 Now run Cell 2.")

if __name__ == "__main__":
    main()
