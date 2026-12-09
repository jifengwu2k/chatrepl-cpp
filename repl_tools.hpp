#ifndef REPL_TOOLS_HPP
#define REPL_TOOLS_HPP

// Copyright (c) 2026 Jifeng Wu. Licensed under the MIT License.

#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <utf8cpp/utf8.h>

#include "chat_completions_conversation_with_tools.hpp"

namespace chatrepl {

namespace fs = std::filesystem;

struct ToolResult {
    std::string text;
    std::vector<std::string> images;
};

struct ReadParameters {
    std::string path;
    std::optional<long> offset;
    std::optional<long> limit;
};

struct WriteParameters {
    std::string path;
    std::string content;
};

struct EditReplacement {
    std::string old_text;
    std::string new_text;
};

struct EditParameters {
    std::string path;
    std::vector<EditReplacement> edits;
};

struct ShellParameters {
    std::string command;
};

} // namespace chatrepl

namespace chat_completions {

template <>
struct Record<chatrepl::ReadParameters> {
    static constexpr auto fields = std::tuple{
        field<"path", &chatrepl::ReadParameters::path>,
        field<"offset", &chatrepl::ReadParameters::offset>,
        field<"limit", &chatrepl::ReadParameters::limit>
    };
};

template <>
struct Record<chatrepl::WriteParameters> {
    static constexpr auto fields = std::tuple{
        field<"path", &chatrepl::WriteParameters::path>,
        field<"content", &chatrepl::WriteParameters::content>
    };
};

template <>
struct Record<chatrepl::EditReplacement> {
    static constexpr auto fields = std::tuple{
        field<"oldText", &chatrepl::EditReplacement::old_text>,
        field<"newText", &chatrepl::EditReplacement::new_text>
    };
};

template <>
struct Record<chatrepl::EditParameters> {
    static constexpr auto fields = std::tuple{
        field<"path", &chatrepl::EditParameters::path>,
        field<"edits", &chatrepl::EditParameters::edits>
    };
};

template <>
struct Record<chatrepl::ShellParameters> {
    static constexpr auto fields = std::tuple{field<"command", &chatrepl::ShellParameters::command>};
};

} // namespace chat_completions

namespace chatrepl {

inline fs::path checked_path(const std::string& text) {
    if (text.empty() || text.find('\0') != std::string::npos) {
        throw std::invalid_argument("Expected a nonempty file path without NUL bytes");
    }
    return fs::path(text);
}

inline std::ifstream open_input(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::system_error(errno, std::generic_category(), "Cannot read " + path.string());
    }
    input.exceptions(std::ios::badbit);
    return input;
}

inline std::string read_bytes(const fs::path& path) {
    auto input = open_input(path);
    return std::string(std::istreambuf_iterator<char>(input), {});
}

inline std::string read_text(const fs::path& path) {
    auto text = read_bytes(path);
    if (!utf8::is_valid(text)) {
        throw std::runtime_error("Invalid UTF-8 in " + path.string());
    }
    return text;
}

inline void write_bytes(const fs::path& path, const std::string_view& text) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    try {
        output.open(path, std::ios::binary | std::ios::trunc);
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
        output.close();
    } catch (const std::ios_base::failure& error) {
        throw std::runtime_error("Cannot write " + path.string() + ": " + error.what());
    }
}

class TemporaryFile {
public:
    explicit TemporaryFile(const fs::path& directory)
        : path_() {
        auto pattern = (directory / ".chatrepl.XXXXXX").string();
        const auto descriptor = mkstemp(pattern.data());
        if (descriptor == -1) {
            throw std::system_error(errno, std::generic_category(),
                                    "Cannot create temporary file in " + directory.string());
        }
        try {
            if (close(descriptor) == -1) {
                throw std::system_error(errno, std::generic_category(), "Cannot close " + pattern);
            }
            path_ = pattern;
        } catch (...) {
            unlink(pattern.c_str());
            throw;
        }
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile(TemporaryFile&&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    TemporaryFile& operator=(TemporaryFile&&) = delete;

    ~TemporaryFile() {
        if (!path_.empty()) {
            unlink(path_.c_str());
        }
    }

    const fs::path& path() const noexcept {
        return path_;
    }

    void rename_to(const fs::path& target) {
        fs::rename(path_, target);
        path_.clear();
    }

private:
    fs::path path_;
};

inline void write_text(const fs::path& path, const std::string_view& text) {
    if (!utf8::is_valid(text)) {
        throw std::invalid_argument("Cannot write invalid UTF-8 to " + path.string());
    }
    const auto target = fs::is_symlink(path) ? fs::canonical(path) : path;
    struct stat existing{};
    bool preserve_mode = false;
    if (stat(target.c_str(), &existing) == 0) {
        if (!S_ISREG(existing.st_mode)) {
            throw std::invalid_argument("Expected a regular file: " + path.string());
        }
        if (access(target.c_str(), W_OK) == -1) {
            throw std::system_error(errno, std::generic_category(), "Cannot write " + path.string());
        }
        preserve_mode = true;
    } else if (errno != ENOENT) {
        throw std::system_error(errno, std::generic_category(), "Cannot inspect " + path.string());
    }

    TemporaryFile temporary(target.has_parent_path() ? target.parent_path() : fs::path("."));
    write_bytes(temporary.path(), text);
    if (preserve_mode && chmod(temporary.path().c_str(), existing.st_mode & 0777) == -1) {
        throw std::system_error(errno, std::generic_category(), "Cannot preserve permissions for " + path.string());
    }
    temporary.rename_to(target);
}

inline std::optional<std::string_view> image_mime(const fs::path& path) {
    auto extension = path.extension().string();
    std::ranges::transform(extension, extension.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    constexpr std::array formats{
        std::pair{".jpg", "image/jpeg"}, std::pair{".jpeg", "image/jpeg"},
        std::pair{".png", "image/png"}, std::pair{".gif", "image/gif"},
        std::pair{".webp", "image/webp"}, std::pair{".bmp", "image/bmp"}
    };
    for (const auto& [suffix, mime] : formats) {
        if (extension == suffix) {
            return mime;
        }
    }
    return std::nullopt;
}

inline std::string image_data_url(const fs::path& path, const std::string_view& mime) {
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto file = open_input(path);
    std::string encoded = "data:" + std::string(mime) + ";base64,";
    std::array<unsigned char, 3> bytes{};
    auto next = bytes.begin();
    const auto encode = [&](const auto count) {
        const auto [first, second, third] = bytes;
        encoded += alphabet[first >> 2];
        encoded += alphabet[((first & 3) << 4) | (second >> 4)];
        encoded += count > 1 ? alphabet[((second & 15) << 2) | (third >> 6)] : '=';
        encoded += count > 2 ? alphabet[third & 63] : '=';
    };
    for (const auto byte : std::ranges::subrange(std::istreambuf_iterator<char>(file),
                                                std::istreambuf_iterator<char>())) {
        *next++ = static_cast<unsigned char>(byte);
        if (next == bytes.end()) {
            encode(bytes.size());
            bytes.fill(0);
            next = bytes.begin();
        }
    }
    if (next != bytes.begin()) {
        encode(next - bytes.begin());
    }
    return encoded;
}

inline std::string image_data_url(const fs::path& path) {
    const auto mime = image_mime(path);
    if (!mime) {
        throw std::invalid_argument("Unsupported image type: " + path.string());
    }
    return image_data_url(path, *mime);
}

inline ToolResult read_tool(const ReadParameters& parameters) {
    const auto path = checked_path(parameters.path);
    if (const auto mime = image_mime(path)) {
        return {"Read image file [" + std::string(*mime) + "]", {image_data_url(path, *mime)}};
    }
    const auto offset = parameters.offset.value_or(1);
    if (offset < 1 || (parameters.limit && *parameters.limit < 0)) {
        throw std::invalid_argument("Read requires offset >= 1 and limit >= 0");
    }
    auto file = open_input(path);
    std::string selected;
    std::string line;
    long total = 0;
    long count = 0;
    while (std::getline(file, line)) {
        if (++total >= offset && (!parameters.limit || count < *parameters.limit)) {
            selected += line;
            if (!file.eof()) {
                selected += '\n';
            }
            ++count;
        }
    }
    if (offset > std::max(1L, total)) {
        throw std::out_of_range("Offset " + std::to_string(offset)
                                + " is beyond end of file (" + std::to_string(total) + " lines)");
    }
    const auto end = offset - 1 + count;
    if (end < total) {
        selected += "\n\n[" + std::to_string(total - end)
            + " more lines in file. Use offset=" + std::to_string(end + 1) + " to continue.]";
    }
    return {utf8::replace_invalid(selected), {}};
}

inline ToolResult write_tool(const WriteParameters& parameters) {
    const auto path = checked_path(parameters.path);
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    write_text(path, parameters.content);
    return {"Successfully wrote " + std::to_string(utf8::distance(parameters.content.begin(), parameters.content.end()))
            + " characters to " + parameters.path, {}};
}

struct EditSpan {
    std::size_t start;
    std::size_t end;
    std::string_view replacement;
};

inline std::string apply_exact_edits(const std::string& original,
                                    const std::vector<EditReplacement>& edits) {
    std::vector<EditSpan> spans;
    spans.reserve(edits.size());
    for (const auto& edit : edits) {
        const auto error_prefix = "Edit " + std::to_string(spans.size() + 1) + ": ";
        if (edit.old_text.empty()) {
            throw std::invalid_argument(error_prefix + "oldText must not be empty");
        }
        const auto start = original.find(edit.old_text);
        if (start == std::string::npos) {
            throw std::invalid_argument(error_prefix + "oldText not found");
        }
        if (original.find(edit.old_text, start + 1) != std::string::npos) {
            throw std::invalid_argument(error_prefix + "oldText must match exactly once");
        }
        spans.push_back({start, start + edit.old_text.size(), edit.new_text});
    }
    std::ranges::sort(spans, {}, &EditSpan::start);
    std::string updated;
    std::size_t cursor = 0;
    for (const auto& span : spans) {
        if (span.start < cursor) {
            throw std::invalid_argument("Edits overlap");
        }
        updated.append(original, cursor, span.start - cursor);
        updated.append(span.replacement);
        cursor = span.end;
    }
    updated.append(original, cursor);
    return updated;
}

inline std::string shell_quote(const std::string_view& text) {
    if (text.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("Shell arguments cannot contain NUL bytes");
    }
    std::string result = "'";
    for (const auto character : text) {
        if (character == '\'') {
            result += "'\\''";
        } else {
            result += character;
        }
    }
    result += '\'';
    return result;
}

class CommandPipe {
public:
    explicit CommandPipe(const std::string& command)
        : pipe_(popen(command.c_str(), "r")) {
        if (!pipe_) {
            throw std::system_error(errno, std::generic_category(), "Cannot start subprocess");
        }
    }

    CommandPipe(const CommandPipe&) = delete;
    CommandPipe(CommandPipe&&) = delete;
    CommandPipe& operator=(const CommandPipe&) = delete;
    CommandPipe& operator=(CommandPipe&&) = delete;

    ~CommandPipe() {
        if (pipe_) {
            pclose(pipe_);
        }
    }

    std::string read_all(bool tee) const {
        std::string result;
        std::array<char, 4096> buffer{};
        for (;;) {
            const auto count = read(fileno(pipe_), buffer.data(), buffer.size());
            if (count == -1 && errno == EINTR) {
                continue;
            }
            if (count == -1) {
                throw std::system_error(errno, std::generic_category(), "Cannot read subprocess output");
            }
            if (count == 0) {
                return result;
            }
            result.append(buffer.data(), static_cast<std::size_t>(count));
            if (tee) {
                std::cout.write(buffer.data(), count) << std::flush;
            }
        }
    }

    int wait() {
        const auto status = pclose(std::exchange(pipe_, nullptr));
        if (status == -1) {
            throw std::system_error(errno, std::generic_category(), "Cannot wait for subprocess");
        }
        return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
    }

private:
    FILE* pipe_;
};

inline ToolResult edit_tool(const EditParameters& parameters) {
    const auto path = checked_path(parameters.path);
    const auto original = read_text(path);
    const auto updated = apply_exact_edits(original, parameters.edits);
    if (original == updated) {
        return {"No changes made.", {}};
    }

    TemporaryFile previous(fs::temp_directory_path());
    TemporaryFile replacement(fs::temp_directory_path());
    write_bytes(previous.path(), original);
    write_bytes(replacement.path(), updated);

    CommandPipe diff("exec diff -u " + shell_quote(previous.path().string())
                     + " " + shell_quote(replacement.path().string()) + " 2>&1");
    auto output = diff.read_all(false);
    const auto status = diff.wait();
    if (status != 1 || !output.starts_with("--- ")) {
        throw std::runtime_error("Cannot generate unified diff: " + output);
    }
    const auto first_line = output.find('\n');
    const auto second_line = output.find('\n', first_line + 1);
    if (first_line == std::string::npos || second_line == std::string::npos) {
        throw std::runtime_error("Unexpected unified diff output");
    }

    write_text(path, updated);
    return {"Applied " + std::to_string(parameters.edits.size()) + " edit(s) to " + parameters.path
            + "\n\n--- " + parameters.path + "\n+++ " + parameters.path + output.substr(second_line), {}};
}

inline std::string environment(const char* name) {
    const auto* value = std::getenv(name);
    return value ? value : "";
}

inline ToolResult shell_tool(const ShellParameters& parameters) {
    auto shell = environment("SHELL");
    if (shell.empty()) {
        shell = "/bin/sh";
    }
    std::cout << "$ " << parameters.command << '\n' << std::flush;
    CommandPipe process("exec " + shell_quote(shell) + " -lc "
                        + shell_quote(parameters.command) + " 2>&1");
    const auto output = process.read_all(true);
    const auto status = process.wait();
    return {"Exit code: " + std::to_string(status) + "\n\n" + utf8::replace_invalid(output), {}};
}

struct RegisteredTool {
    chat_completions::Tool definition;
    std::function<ToolResult(const chat_completions::Json&)> run;
    bool output_is_live;
};

template <typename Parameters>
RegisteredTool register_tool(const std::string& name, const std::string& description,
                             std::invocable<const Parameters&> auto handler, bool output_is_live = false) {
    return {
        chat_completions::make_tool<Parameters>(name, description),
        [handler](const chat_completions::Json& json) {
            return std::invoke(handler, chat_completions::decode_arguments<Parameters>(json));
        },
        output_is_live
    };
}

inline std::vector<RegisteredTool> available_tools() {
    return {
        register_tool<ReadParameters>("read",
            "Read a UTF-8 file or image. Text reads accept a 1-based line offset and a line limit.",
            read_tool),
        register_tool<WriteParameters>("write",
            "Write a UTF-8 file, creating parent directories as needed.", write_tool),
        register_tool<EditParameters>("edit",
            "Replace exact text in one file. Each oldText must occur once in the original file. "
            "Edits must not overlap.", edit_tool),
        register_tool<ShellParameters>("shell",
            "Run a command in the current directory using the user's shell. Capture stdout and stderr.",
            shell_tool, true)
    };
}

} // namespace chatrepl

#endif
