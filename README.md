# chatrepl

A POSIX C++20 port of Jifeng Wu’s Python `chatrepl`. It talks to OpenAI-compatible Chat Completions endpoints and supports streaming, images, and local file and shell tools.

[Original Python project on GitHub](https://github.com/jifengwu2k/chatrepl) · [Python package on PyPI](https://pypi.org/project/chatrepl/)

## Build

Install a C++20 compiler, pkg-config, the libcurl development package (7.85 or later), and the GNU Readline development package. On Debian and Ubuntu these are provided by `g++`, `pkg-config`, `libcurl4-openssl-dev`, and `libreadline-dev`.

```sh
./build.sh
```

The script also accepts `--debug`, `--install`, and `--clean`. The install destination is `${PREFIX:-$HOME/.local}/bin`. Set `CXX` to select a compiler. Use `PKG_CONFIG_PATH` and `LDFLAGS` when linking against libraries in a nonstandard prefix.

## Use

```sh
./chatrepl -u https://api.openai.com/v1 -m MODEL
printf '%s\n' 'Summarize this input' | ./chatrepl -u https://api.openai.com/v1 -m MODEL
```

Pass the API key via `OPENAI_API_KEY` or `--api-key`. Provide an initial prompt as positional arguments or pipe one in on standard input. The REPL opens when standard input is a terminal. Use `--no-stream` for regular responses.

Use `--system-prompt 'Your instructions here'` to set the base system prompt. It defaults to `You are a helpful assistant.` Project instruction files are appended when enabled, including after `/reset`.

Type a message to send it or enter `/help` to list REPL commands. `/append`, `/multiline`, `/txt`, and `/img` add inputs for the next `/send`. The editor comes from `$VISUAL` or `$EDITOR`, falling back to `vi`. `/save` and `/load` use the same JSON message array as the Python package. `/load` appends messages and uses the current session's system prompt. File paths in REPL commands are taken as entered and can contain spaces.

The model can call `read`, `write`, `edit`, and `shell` with the current process's permissions. Shell output appears live and is returned to the model. One project instruction file per directory is added to the system prompt, from the outermost ancestor to the current directory. `AGENTS.override.md` takes precedence, followed by `AGENTS.md` and `CLAUDE.md`. Use `--no-context-files` to skip discovery.

## Conversation header

Include `chat_completions_conversation_with_tools.hpp` in a C++20 translation unit. Use the vendored nlohmann/json header via `-Ivendor` or provide nlohmann/json on your include path, and compile and link with libcurl. The conversation library has no separate source file and does not depend on CLI11, Readline, or the REPL.

Declare each tool's arguments as a struct and describe its JSON fields once. The same descriptors generate the tool's JSON Schema and validate and decode incoming arguments. An optional field can be omitted. A present value must match its declared type.

```cpp
#include "chat_completions_conversation_with_tools.hpp"

struct LookupParameters {
    std::string query;
    std::optional<int> limit;
};

template <>
struct chat_completions::Record<LookupParameters> {
    static constexpr auto fields = std::tuple{
        chat_completions::field<"query", &LookupParameters::query>,
        chat_completions::field<"limit", &LookupParameters::limit>
    };
};

auto tool = chat_completions::make_tool<LookupParameters>("lookup", "Look up a query");
auto arguments = chat_completions::decode_arguments<LookupParameters>(
    chat_completions::Json::parse(R"({"query":"example"})"));
```

Construct a `chat_completions::Conversation` with an endpoint, a system prompt, and any tool definitions. Call `complete()` or `stream()` with optional user text and an image URL. The library returns the assistant reply and tool calls. Callers execute their registered tools, append results with `append_tool_message()`, and request the next response. Failed or incomplete completions leave the conversation history intact. For streams, callbacks can receive partial output before an error.
