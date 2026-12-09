// Copyright (c) 2026 Jifeng Wu. Licensed under the MIT License.

#include <cerrno>
#include <clocale>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

#include <readline/history.h>
#include <readline/readline.h>

#include <CLI11.hpp>

#include "chat_completions_conversation_with_tools.hpp"
#include "repl_tools.hpp"

namespace {

namespace completion = chat_completions;
namespace repl = chatrepl;
namespace fs = std::filesystem;

using repl::environment;

struct SystemPrompt {
    std::vector<fs::path> context_paths;
    std::string text;
};

struct SystemPromptOptions {
    std::string base;
    bool no_context_files;
};

SystemPrompt system_prompt(const SystemPromptOptions& options) {
    SystemPrompt prompt{{}, options.base};
    if (options.no_context_files) {
        return prompt;
    }
    constexpr std::array names{
        "AGENTS.override.md", "AGENTS.md", "AGENTS.MD", "CLAUDE.md", "CLAUDE.MD"
    };
    auto directory = fs::current_path();
    for (;;) {
        for (const auto* name : names) {
            auto path = directory / name;
            if (fs::is_regular_file(path)) {
                prompt.context_paths.push_back(std::move(path));
                break;
            }
        }
        const auto parent = directory.parent_path();
        if (parent == directory) {
            break;
        }
        directory = parent;
    }
    std::ranges::reverse(prompt.context_paths);
    if (!prompt.context_paths.empty()) {
        prompt.text += "\n\nFollow the project instructions from these files in addition to the base prompt.\n";
    }
    for (const auto& path : prompt.context_paths) {
        prompt.text += "\n--- " + path.string() + " ---\n";
        prompt.text += repl::read_text(path) + "\n";
    }
    return prompt;
}

enum class StreamOutput { initial, reasoning, content, tool_calls };

completion::AssistantResponse stream_response(completion::Conversation& conversation,
                                              const completion::UserInput& input, bool debug) {
    auto last = StreamOutput::initial;
    const auto start_section = [&](StreamOutput next, const std::string_view& heading) {
        if (next != last) {
            if (last != StreamOutput::initial) {
                std::cout << '\n';
            }
            std::cout << heading;
            last = next;
        }
    };
    const completion::StreamCallbacks callbacks{
        [&](const std::string& text) {
            start_section(StreamOutput::content, "");
            std::cout << text << std::flush;
        },
        [&](const std::string& text) {
            start_section(StreamOutput::reasoning, "[reasoning]\n");
            std::cout << text << std::flush;
        },
        [&](const completion::Json& delta) {
            start_section(StreamOutput::tool_calls, "[assistant is preparing tool calls]\n");
            if (debug) {
                std::cout << delta.dump() << '\n';
            }
            std::cout << std::flush;
        }
    };
    try {
        auto response = conversation.stream(input, callbacks);
        if (last != StreamOutput::initial) {
            std::cout << '\n';
        }
        return response;
    } catch (...) {
        if (last != StreamOutput::initial) {
            std::cout << '\n' << std::flush;
        }
        throw;
    }
}

void run_turn(completion::Conversation& conversation, const std::vector<repl::RegisteredTool>& tools,
              const completion::UserInput& input, bool stream, bool debug) {
    auto pending = input;
    for (;;) {
        const auto response = stream ? stream_response(conversation, pending, debug)
                                     : conversation.complete(pending);
        if (!stream) {
            if (!response.reasoning_content.empty()) {
                std::cout << "[reasoning]\n" << response.reasoning_content << '\n';
            }
            if (!response.content.empty()) {
                std::cout << response.content << '\n';
            }
        }
        if (response.tool_calls.empty()) {
            return;
        }

        std::vector<std::string> images;
        for (const auto& call : response.tool_calls) {
            std::cout << "\n[tool " << call.name << "]\n" << std::flush;
            const auto tool = std::ranges::find_if(tools, [&](const auto& candidate) {
                return candidate.definition.name == call.name;
            });
            repl::ToolResult result;
            auto output_is_live = false;
            try {
                if (tool == tools.end()) {
                    throw std::invalid_argument("Unknown tool: " + call.name);
                }
                result = tool->run(completion::Json::parse(call.arguments));
                output_is_live = tool->output_is_live;
            } catch (const std::exception& error) {
                result.text = "Error: " + std::string(error.what());
            }
            std::cout << result.text.substr(0, output_is_live ? result.text.find('\n') : std::string::npos) << '\n';
            conversation.append_tool_message(call.id, result.text);
            for (auto& image : result.images) {
                images.push_back(std::move(image));
            }
        }
        for (const auto& image : images) {
            conversation.append_user_message({"Attached image from tool result:", image});
        }
        pending = {};
    }
}

void print_help() {
    std::cout << R"(Enter a message to send it. Use // to send a message beginning with /.
  /send [TEXT]     Send text or continue the conversation without adding a message
  /append TEXT     Append a message without sending
  /multiline      Open $VISUAL or $EDITOR and append the result
  /txt PATH       Append a UTF-8 text file
  /img PATH       Append a local image
  /stream on|off  Set streaming for subsequent turns
  /save PATH      Save the transcript as JSON
  /load PATH      Append messages from a JSON transcript
  /reset          Clear the transcript and reload project instructions
  /help           Show these commands
  /quit           Exit
)";
}

std::string edit_message() {
    repl::TemporaryFile temporary(fs::temp_directory_path());
    auto editor = environment("VISUAL");
    if (editor.empty()) {
        editor = environment("EDITOR");
    }
    if (editor.empty()) {
        editor = "vi";
    }
    if (std::system((editor + " " + repl::shell_quote(temporary.path().string())).c_str()) != 0) {
        throw std::runtime_error("Editor did not exit successfully");
    }
    return repl::read_text(temporary.path());
}

bool interactive_line(const std::string& line, completion::Conversation& conversation,
                      const std::vector<repl::RegisteredTool>& tools, bool& stream,
                      const SystemPromptOptions& system_prompt_options, bool debug) {
    if (!line.starts_with('/') || line.starts_with("//")) {
        run_turn(conversation, tools, {line.starts_with("//") ? line.substr(1) : line, {}}, stream, debug);
        return true;
    }

    const auto separator = line.find_first_of(" \t");
    const auto command = line.substr(0, separator);
    const auto argument_start = separator == std::string::npos
        ? std::string::npos : line.find_first_not_of(" \t", separator);
    const auto argument = argument_start == std::string::npos ? std::string{} : line.substr(argument_start);

    if (command == "/quit") {
        return false;
    }
    if (command == "/help") {
        print_help();
    } else if (command == "/send") {
        run_turn(conversation, tools,
                 {argument.empty() ? std::nullopt : std::optional(argument), {}}, stream, debug);
    } else if (command == "/append") {
        conversation.append_user_message({argument, {}});
    } else if (command == "/multiline") {
        const auto text = edit_message();
        if (!text.empty()) {
            conversation.append_user_message({text, {}});
        }
    } else if (command == "/txt") {
        conversation.append_user_message({repl::read_text(repl::checked_path(argument)), {}});
    } else if (command == "/img") {
        conversation.append_user_message({{}, repl::image_data_url(repl::checked_path(argument))});
    } else if (command == "/stream") {
        if (argument != "on" && argument != "off") {
            throw std::invalid_argument("Usage: /stream on or /stream off");
        }
        stream = argument == "on";
    } else if (command == "/reset") {
        conversation.set_system_prompt(system_prompt(system_prompt_options).text);
        conversation.reset();
    } else if (command == "/save") {
        const auto path = repl::checked_path(argument);
        const auto& messages = conversation.messages();
        repl::write_text(path, completion::Json(messages).dump(2) + "\n");
        std::cout << "Saved " << messages.size() - 1 << " message(s) to " << path.string() << '\n';
    } else if (command == "/load") {
        const auto path = repl::checked_path(argument);
        const auto count = conversation.append_messages(completion::Json::parse(repl::read_text(path)));
        std::cout << "Loaded " << count << " message(s) from " << path.string() << '\n';
    } else {
        throw std::invalid_argument("Unknown command " + command + ". Enter /help for available commands.");
    }
    return true;
}

bool has_text(const std::string_view& text) {
    return text.find_first_not_of(" \f\n\r\t\v") != std::string_view::npos;
}

} // namespace

int main(int argc, char* argv[]) {
    CLI::App cli("OpenAI-compatible Chat Completions REPL");
    completion::Endpoint endpoint{{}, environment("OPENAI_API_KEY"), {}};
    SystemPromptOptions system_prompt_options{"You are a helpful assistant.", false};
    bool no_stream = false;
    bool debug = false;
    std::vector<std::string> words;
    cli.add_option("-k,--api-key", endpoint.api_key, "API key (defaults to OPENAI_API_KEY)");
    cli.add_option("-u,--base-url", endpoint.base_url, "API base URL or full chat/completions URL")->required();
    cli.add_option("-m,--model", endpoint.model, "Model ID")->required();
    cli.add_option("--system-prompt", system_prompt_options.base, "Base system prompt")->capture_default_str();
    cli.add_flag("--no-stream", no_stream, "Use regular responses");
    cli.add_flag("--no-context-files", system_prompt_options.no_context_files,
                 "Skip discovery of project instruction files");
    cli.add_flag("--debug", debug, "Print streamed tool call deltas");
    cli.add_option("prompt", words, "Optional initial prompt");
    try {
        cli.parse(argc, argv);
    } catch (const CLI::ParseError& error) {
        return cli.exit(error);
    }

    try {
        const auto prompt = system_prompt(system_prompt_options);
        const auto tools = repl::available_tools();
        std::vector<completion::Tool> definitions;
        definitions.reserve(tools.size());
        for (const auto& tool : tools) {
            definitions.push_back(tool.definition);
        }
        completion::Conversation conversation(endpoint, prompt.text, definitions);

        const auto interactive = isatty(STDIN_FILENO) != 0;
        auto stream = !no_stream;
        std::string text;
        for (const auto& word : words) {
            if (!text.empty()) {
                text += ' ';
            }
            text += word;
        }
        if (!interactive && !has_text(text)) {
            std::cin.exceptions(std::ios::badbit);
            text.assign(std::istreambuf_iterator<char>(std::cin), {});
        }
        if (has_text(text)) {
            run_turn(conversation, tools, {text, {}}, stream, debug);
        }
        if (!interactive) {
            return EXIT_SUCCESS;
        }

        std::setlocale(LC_CTYPE, "");
        const auto home = environment("HOME");
        const auto history = home.empty() ? fs::path{} : fs::path(home) / ".chatrepl_history";
        if (!history.empty()) {
            const auto error = read_history(history.c_str());
            if (error != 0 && error != ENOENT) {
                std::cerr << "chatrepl: cannot read command history (" << std::generic_category().message(error)
                          << ")\n";
            }
        }

        std::cout << "chatrepl (" << endpoint.model << "). Enter /help for commands.\n";
        for (const auto& path : prompt.context_paths) {
            std::cout << "Loaded " << path.string() << '\n';
        }
        for (;;) {
            const std::unique_ptr<char, decltype(&std::free)> line(readline("chat> "), std::free);
            if (!line) {
                std::cout << '\n';
                break;
            }
            if (!has_text(line.get())) {
                continue;
            }
            add_history(line.get());
            try {
                if (!interactive_line(line.get(), conversation, tools, stream, system_prompt_options, debug)) {
                    break;
                }
            } catch (const std::exception& error) {
                std::cerr << "chatrepl: " << error.what() << '\n';
            }
        }
        if (!history.empty()) {
            const auto error = write_history(history.c_str());
            if (error != 0) {
                std::cerr << "chatrepl: cannot write command history (" << std::generic_category().message(error)
                          << ")\n";
            }
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "chatrepl: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
