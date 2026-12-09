#ifndef CHAT_COMPLETIONS_CONVERSATION_WITH_TOOLS_HPP
#define CHAT_COMPLETIONS_CONVERSATION_WITH_TOOLS_HPP

// Copyright (c) 2026 Jifeng Wu. Licensed under the MIT License.

#include <climits>
#include <cmath>
#include <cstddef>

#include <algorithm>
#include <array>
#include <concepts>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <curl/curl.h>

#include <nlohmann/json.hpp>

namespace chat_completions {

static_assert(CHAR_BIT == 8 && sizeof(short) == 2 && sizeof(int) == 4
              && sizeof(wchar_t) == 4 && sizeof(float) == 4
              && sizeof(long) == 8 && sizeof(double) == 8, "Unsupported POSIX data model");

using Json = nlohmann::json;

template <std::size_t Size>
struct FixedString {
    char value[Size];

    constexpr FixedString(const char (&text)[Size]) : value{} {
        std::ranges::copy(text, value);
    }

    constexpr std::string_view view() const {
        return {value, Size - 1};
    }
};

template <FixedString Name, auto Member>
    requires std::is_member_object_pointer_v<decltype(Member)>
struct Field {
    static constexpr auto name = Name;
    static constexpr auto member = Member;
};

template <FixedString Name, auto Member>
inline constexpr Field<Name, Member> field{};

// Specialize Record<T> with a static constexpr tuple of field descriptors.
template <typename T>
struct Record;

template <typename T>
concept DescribedRecord = requires { Record<T>::fields; };

namespace detail {

template <typename T>
struct IsOptional : std::false_type {};

template <typename T>
struct IsOptional<std::optional<T>> : std::true_type {
    using Value = T;
};

template <typename T>
struct IsVector : std::false_type {};

template <typename T, typename Allocator>
struct IsVector<std::vector<T, Allocator>> : std::true_type {
    using Value = T;
};

template <typename T, typename Descriptor>
using MemberType = std::remove_cvref_t<decltype(std::declval<T&>().*Descriptor::member)>;

template <typename... Descriptors>
consteval bool unique_field_names(const std::tuple<Descriptors...>&) {
    constexpr std::array<std::string_view, sizeof...(Descriptors)> names{
        Descriptors::name.view()...
    };
    for (const auto& name : names) {
        if (name.empty() || std::ranges::count(names, name) != 1) {
            return false;
        }
    }
    return true;
}

template <typename T, typename... Ancestors>
Json schema() {
    if constexpr ((std::same_as<T, Ancestors> || ...)) {
        static_assert(!(std::same_as<T, Ancestors> || ...), "Recursive tool schemas are unsupported");
    } else if constexpr (DescribedRecord<T>) {
        static_assert(unique_field_names(Record<T>::fields), "Field names must be nonempty and unique");
        Json properties = Json::object();
        Json required = Json::array();
        const auto add_field = [&]<typename Descriptor>(Descriptor) {
            using Value = MemberType<T, Descriptor>;
            const auto name = Descriptor::name.view();
            if constexpr (IsOptional<Value>::value) {
                properties[name] = schema<typename IsOptional<Value>::Value, Ancestors..., T>();
            } else {
                properties[name] = schema<Value, Ancestors..., T>();
                required.push_back(name);
            }
        };
        std::apply([&](auto... descriptors) { (add_field(descriptors), ...); }, Record<T>::fields);
        return {{"type", "object"}, {"properties", std::move(properties)},
                {"required", std::move(required)}, {"additionalProperties", false}};
    } else if constexpr (IsVector<T>::value) {
        return {{"type", "array"}, {"items", schema<typename IsVector<T>::Value, Ancestors..., T>()}};
    } else if constexpr (std::same_as<T, std::string>) {
        return {{"type", "string"}};
    } else if constexpr (std::same_as<T, bool>) {
        return {{"type", "boolean"}};
    } else if constexpr (std::integral<T>) {
        return {{"type", "integer"}};
    } else if constexpr (std::floating_point<T>) {
        return {{"type", "number"}};
    } else if constexpr (std::same_as<T, std::nullptr_t>) {
        return {{"type", "null"}};
    } else {
        static_assert(!std::is_same_v<T, T>, "Unsupported field type in tool schema");
    }
}

template <typename T>
T decode(const Json& json, const std::string& path) {
    const auto invalid = [&](const std::string& expected) {
        return std::invalid_argument(path + ": expected " + expected);
    };
    if constexpr (DescribedRecord<T>) {
        static_assert(unique_field_names(Record<T>::fields), "Field names must be nonempty and unique");
        if (!json.is_object()) {
            throw invalid("an object");
        }
        T result{};
        std::size_t recognized = 0;
        const auto read_field = [&]<typename Descriptor>(Descriptor) {
            using Value = MemberType<T, Descriptor>;
            const auto name = Descriptor::name.view();
            const auto value = json.find(name);
            const auto field_path = path + "." + std::string(name);
            recognized += value != json.end();
            if constexpr (IsOptional<Value>::value) {
                if (value != json.end()) {
                    result.*Descriptor::member = decode<typename IsOptional<Value>::Value>(*value, field_path);
                }
            } else {
                if (value == json.end()) {
                    throw std::invalid_argument(field_path + ": missing required field");
                }
                result.*Descriptor::member = decode<Value>(*value, field_path);
            }
        };
        std::apply([&](auto... descriptors) { (read_field(descriptors), ...); }, Record<T>::fields);
        if (recognized != json.size()) {
            throw std::invalid_argument(path + ": contains an unknown field");
        }
        return result;
    } else if constexpr (IsVector<T>::value) {
        if (!json.is_array()) {
            throw invalid("an array");
        }
        T result;
        result.reserve(json.size());
        for (const auto& item : json) {
            result.push_back(decode<typename IsVector<T>::Value>(
                item, path + "[" + std::to_string(result.size()) + "]"));
        }
        return result;
    } else if constexpr (std::same_as<T, std::string>) {
        if (!json.is_string()) {
            throw invalid("a string");
        }
        return json.get<T>();
    } else if constexpr (std::same_as<T, bool>) {
        if (!json.is_boolean()) {
            throw invalid("a boolean");
        }
        return json.get<T>();
    } else if constexpr (std::integral<T>) {
        if (json.is_number_unsigned()) {
            const auto value = json.get<Json::number_unsigned_t>();
            if (value <= static_cast<Json::number_unsigned_t>(std::numeric_limits<T>::max())) {
                return static_cast<T>(value);
            }
        } else if (json.is_number_integer()) {
            const auto value = json.get<Json::number_integer_t>();
            if constexpr (std::is_signed_v<T>) {
                if (value >= std::numeric_limits<T>::lowest() && value <= std::numeric_limits<T>::max()) {
                    return static_cast<T>(value);
                }
            } else if (value >= 0
                       && static_cast<Json::number_unsigned_t>(value) <= std::numeric_limits<T>::max()) {
                return static_cast<T>(value);
            }
        }
        throw invalid("an integer in range");
    } else if constexpr (std::floating_point<T>) {
        if (!json.is_number()) {
            throw invalid("a number in range");
        }
        const auto value = json.get<long double>();
        if (!std::isfinite(value) || std::fabs(value) > std::numeric_limits<T>::max()) {
            throw invalid("a number in range");
        }
        return static_cast<T>(value);
    } else if constexpr (std::same_as<T, std::nullptr_t>) {
        if (!json.is_null()) {
            throw invalid("null");
        }
        return nullptr;
    } else {
        static_assert(!std::is_same_v<T, T>, "Unsupported field type in tool arguments");
    }
}

} // namespace detail

template <typename T>
Json json_schema() {
    return detail::schema<T>();
}

template <DescribedRecord T>
T decode_arguments(const Json& json) {
    return detail::decode<T>(json, "arguments");
}

struct Tool {
    std::string name;
    std::string description;
    Json parameters;

    Json payload() const {
        return {{"type", "function"}, {"function", {
            {"name", name}, {"description", description}, {"parameters", parameters}
        }}};
    }
};

template <DescribedRecord T>
Tool make_tool(const std::string& name, const std::string& description) {
    return {name, description, json_schema<T>()};
}

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;

    Json payload() const {
        return {{"id", id}, {"type", "function"}, {"function", {
            {"name", name}, {"arguments", arguments}
        }}};
    }
};

struct AssistantResponse {
    std::string content;
    std::vector<ToolCall> tool_calls;
    std::string reasoning_content;
    std::string finish_reason;
};

class CompletionError : public std::runtime_error {
public:
    explicit CompletionError(const std::string& message)
        : std::runtime_error(message) {}
    CompletionError(const std::string& message, const AssistantResponse& partial_response)
        : std::runtime_error(message), partial_response_(partial_response) {}

    CompletionError(const CompletionError&) = default;
    CompletionError(CompletionError&&) noexcept = default;
    CompletionError& operator=(const CompletionError&) = default;
    CompletionError& operator=(CompletionError&&) noexcept = default;
    ~CompletionError() override = default;

    const std::optional<AssistantResponse>& partial_response() const noexcept {
        return partial_response_;
    }

private:
    std::optional<AssistantResponse> partial_response_;
};

struct UserInput {
    std::optional<std::string> text;
    std::optional<std::string> image_url;
};

struct StreamCallbacks {
    std::function<void(const std::string&)> on_content;
    std::function<void(const std::string&)> on_reasoning;
    std::function<void(const Json&)> on_tool_call_delta;
};

struct Endpoint {
    std::string base_url;
    std::string api_key;
    std::string model;
};

inline std::string resolve_chat_completions_url(const std::string& base_url) {
    if ((!base_url.starts_with("https://") && !base_url.starts_with("http://"))
        || base_url.find_first_of("?#\r\n") != std::string::npos
        || base_url.find('\0') != std::string::npos) {
        throw std::invalid_argument("Expected an HTTP(S) base URL or chat/completions endpoint");
    }
    const auto scheme_end = base_url.find("://") + 3;
    auto url = base_url.substr(0, base_url.find_last_not_of('/') + 1);
    if (url.size() <= scheme_end || url[scheme_end] == '/') {
        throw std::invalid_argument("Chat completions URL is missing a hostname");
    }
    if (!url.ends_with("/chat/completions")) {
        url += "/chat/completions";
    }
    return url;
}

namespace detail {

class CurlRuntime {
public:
    CurlRuntime() {
        const auto result = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (result != CURLE_OK) {
            throw CompletionError(curl_easy_strerror(result));
        }
    }

    CurlRuntime(const CurlRuntime&) = delete;
    CurlRuntime(CurlRuntime&&) = delete;
    CurlRuntime& operator=(const CurlRuntime&) = delete;
    CurlRuntime& operator=(CurlRuntime&&) = delete;

    ~CurlRuntime() {
        curl_global_cleanup();
    }
};

struct HttpTransfer {
    std::function<bool(const std::string_view&)> consume;
    std::string body;
    std::exception_ptr error;
    bool stop_requested;
};

inline std::string post(const std::string& url, const std::string& api_key,
                        const Json& payload,
                        const std::function<bool(const std::string_view&)>& consume = {}) {
    static const CurlRuntime runtime;
    const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), curl_easy_cleanup);
    if (!curl) {
        throw CompletionError("Cannot create a libcurl request");
    }

    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(nullptr, curl_slist_free_all);
    const auto append_header = [&](const std::string& header) {
        auto* list = curl_slist_append(headers.get(), header.c_str());
        if (!list) {
            throw std::bad_alloc();
        }
        if (list != headers.get()) {
            headers.reset(list);
        }
    };
    append_header("Content-Type: application/json");
    append_header(consume ? "Accept: text/event-stream" : "Accept: application/json");
    if (!api_key.empty()) {
        append_header("Authorization: Bearer " + api_key);
    }

    const auto request = payload.dump();
    std::array<char, CURL_ERROR_SIZE> error_buffer{};
    HttpTransfer transfer{consume, {}, {}, false};

    // libcurl passes write_function's opaque argument back on the calling thread.
    struct WriteContext {
        CURL* curl;
        HttpTransfer& transfer;
    };
    WriteContext context{curl.get(), transfer};
    const auto write_function = +[](char* data, std::size_t size, std::size_t count, void* opaque) noexcept {
        auto& [handle, state] = *static_cast<WriteContext*>(opaque);
        try {
            const std::string_view chunk(data, size * count);
            long status = 0;
            char* content_type = nullptr;
            curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &status);
            curl_easy_getinfo(handle, CURLINFO_CONTENT_TYPE, &content_type);
            const std::string_view type = content_type ? content_type : "";
            if (state.consume && status >= 200 && status < 300 && !type.starts_with("application/json")) {
                if (!state.consume(chunk)) {
                    // Stop reading once the SSE terminator arrives, even if the server keeps the connection open.
                    state.stop_requested = true;
                    return std::size_t{0};
                }
            } else {
                state.body.append(chunk);
            }
            return chunk.size();
        } catch (...) {
            state.error = std::current_exception();
            return std::size_t{0};
        }
    };
    const auto set_option = [&](CURLoption option, auto value) {
        const auto code = curl_easy_setopt(curl.get(), option, value);
        if (code != CURLE_OK) {
            throw CompletionError(curl_easy_strerror(code));
        }
    };
    set_option(CURLOPT_URL, url.c_str());
    set_option(CURLOPT_PROTOCOLS_STR, "http,https");
    set_option(CURLOPT_NOSIGNAL, 1L);
    set_option(CURLOPT_CONNECTTIMEOUT, 30L);
    set_option(CURLOPT_ERRORBUFFER, error_buffer.data());
    set_option(CURLOPT_HTTPHEADER, headers.get());
    set_option(CURLOPT_POSTFIELDS, request.data());
    set_option(CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(request.size()));
    set_option(CURLOPT_WRITEFUNCTION, write_function);
    set_option(CURLOPT_WRITEDATA, &context);
    const auto code = curl_easy_perform(curl.get());
    if (transfer.error) {
        std::rethrow_exception(transfer.error);
    }
    if (code != CURLE_OK && !(code == CURLE_WRITE_ERROR && transfer.stop_requested)) {
        throw CompletionError("Request failed: " + std::string(
            error_buffer.front() ? error_buffer.data() : curl_easy_strerror(code)));
    }
    long status = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
    if (status < 200 || status >= 300) {
        throw CompletionError("HTTP " + std::to_string(status) + ": " + transfer.body);
    }
    return std::move(transfer.body);
}

inline std::string optional_string(const Json& object, const std::string_view& key) {
    const auto value = object.find(key);
    return value == object.end() || value->is_null() ? std::string{} : value->get<std::string>();
}

inline void check_object(const Json& response) {
    if (!response.is_object()) {
        throw CompletionError("Expected a chat-completion response object");
    }
    if (response.contains("error")) {
        throw CompletionError("API error: " + response.at("error").dump());
    }
}

inline const Json& choices_in(const Json& response) {
    static const Json empty = Json::array();
    check_object(response);
    const auto choices = response.find("choices");
    if (choices == response.end() || choices->is_null()) {
        return empty;
    }
    if (!choices->is_array()) {
        throw CompletionError("Expected a choices array");
    }
    return *choices;
}

inline std::string reasoning_in(const Json& message) {
    auto reasoning = optional_string(message, "reasoning_content");
    return reasoning.empty() ? optional_string(message, "reasoning") : reasoning;
}

inline const Json& tool_calls_in(const Json& message) {
    static const Json empty = Json::array();
    const auto calls = message.find("tool_calls");
    if (calls == message.end() || calls->is_null()) {
        return empty;
    }
    if (!calls->is_array()) {
        throw CompletionError("Expected a tool_calls array");
    }
    return *calls;
}

inline ToolCall parse_tool_call(const Json& call) {
    const auto type = optional_string(call, "type");
    if (!type.empty() && type != "function") {
        throw CompletionError("Unsupported tool call type: " + type);
    }
    const auto& function = call.at("function");
    const auto& arguments = function.at("arguments");
    return {call.at("id").get<std::string>(), function.at("name").get<std::string>(),
            arguments.is_string() ? arguments.get<std::string>() : arguments.dump()};
}

inline void validate_completion(const AssistantResponse& response) {
    if (response.finish_reason != "stop" && response.finish_reason != "tool_calls") {
        const auto finish = response.finish_reason.empty() ? "(missing)" : response.finish_reason;
        throw CompletionError("Incomplete completion (finish_reason=" + finish + ")", response);
    }
    if (response.tool_calls.empty() == (response.finish_reason == "tool_calls")) {
        throw CompletionError("Tool calls do not match finish_reason", response);
    }
    std::set<std::string> ids;
    for (const auto& call : response.tool_calls) {
        if (call.id.empty() || call.name.empty() || !ids.insert(call.id).second) {
            throw CompletionError("Tool calls require unique IDs and nonempty names", response);
        }
    }
}

inline AssistantResponse read_response(const std::string& body) {
    const auto response = Json::parse(body);
    const auto& choices = choices_in(response);
    if (choices.empty()) {
        throw CompletionError("Response contained no choices");
    }
    const auto& choice = choices.front();
    const auto& message = choice.at("message");
    if (!message.is_object()) {
        throw CompletionError("Expected an assistant message object");
    }
    AssistantResponse result{optional_string(message, "content"), {}, reasoning_in(message),
                             optional_string(choice, "finish_reason")};
    for (const auto& call : tool_calls_in(message)) {
        result.tool_calls.push_back(parse_tool_call(call));
    }
    validate_completion(result);
    return result;
}

// Incrementally parse SSE lines and deliver callbacks in arrival order.
class CompletionStream {
public:
    explicit CompletionStream(const StreamCallbacks& callbacks)
        : callbacks_(callbacks), line_(), event_(), data_(), response_{},
          calls_(), first_line_(true), skip_lf_(false), done_(false) {}

    CompletionStream(const CompletionStream&) = delete;
    CompletionStream(CompletionStream&&) = delete;
    CompletionStream& operator=(const CompletionStream&) = delete;
    CompletionStream& operator=(CompletionStream&&) = delete;
    ~CompletionStream() = default;

    bool feed(const std::string_view& bytes) {
        auto remaining = bytes;
        while (!remaining.empty() && !done_) {
            if (skip_lf_) {
                skip_lf_ = false;
                if (remaining.front() == '\n') {
                    remaining.remove_prefix(1);
                    continue;
                }
            }
            const auto newline = remaining.find_first_of("\r\n");
            line_.append(remaining.substr(0, newline));
            if (newline == std::string_view::npos) {
                return true;
            }
            skip_lf_ = remaining[newline] == '\r';
            remaining.remove_prefix(newline + 1);
            read_line();
            line_.clear();
        }
        return !done_;
    }

    AssistantResponse finish() {
        if (!line_.empty() && !done_) {
            read_line();
        }
        emit_event();
        if (!done_) {
            throw CompletionError("Incomplete completion stream: EOF before [DONE]");
        }
        auto result = partial_response();
        validate_completion(result);
        return result;
    }

    AssistantResponse partial_response() const {
        auto result = response_;
        for (const auto& [index, call] : calls_) {
            result.tool_calls.push_back(call);
        }
        return result;
    }

private:
    void read_line() {
        std::string_view line = line_;
        if (first_line_) {
            first_line_ = false;
            if (line.starts_with("\xef\xbb\xbf")) {
                line.remove_prefix(3);
            }
        }
        if (line.empty()) {
            emit_event();
            return;
        }
        const auto separator = line.find(':');
        const auto field = line.substr(0, separator);
        auto value = separator == std::string_view::npos ? std::string_view{} : line.substr(separator + 1);
        if (value.starts_with(' ')) {
            value.remove_prefix(1);
        }
        if (field == "event") {
            if (data_) {
                emit_event();
            }
            event_ = value;
        } else if (field == "data") {
            // Some providers omit the blank line between complete JSON events.
            if (data_ && (is_done(*data_) || Json::accept(*data_))) {
                emit_event();
            }
            if (data_) {
                data_->append("\n").append(value);
            } else {
                data_ = value;
            }
        }
    }

    static bool is_done(const std::string_view& data) {
        const auto start = data.find_first_not_of(" \t\r\n");
        return start != std::string_view::npos
            && data.substr(start, data.find_last_not_of(" \t\r\n") - start + 1) == "[DONE]";
    }

    void emit_event() {
        auto event = std::exchange(event_, {});
        auto data = std::exchange(data_, std::nullopt);
        if (done_ || !data || event == "ping" || event == "keepalive") {
            return;
        }
        if (event == "error") {
            throw CompletionError("Streaming API error: " + *data);
        }
        if (is_done(*data)) {
            done_ = true;
            return;
        }
        const auto chunk = Json::parse(*data);
        const auto& choices = choices_in(chunk);
        if (choices.empty()) {
            return;
        }
        const auto& choice = choices.front();
        if (!choice.is_object()) {
            throw CompletionError("Expected a streamed choice with an object delta");
        }
        const auto finish_reason = optional_string(choice, "finish_reason");
        const auto delta_field = choice.find("delta");
        static const Json empty_delta = Json::object();
        const auto& delta = delta_field == choice.end() || delta_field->is_null() ? empty_delta : *delta_field;
        if (!delta.is_object()) {
            throw CompletionError("Expected a streamed choice with an object delta");
        }
        const auto content = optional_string(delta, "content");
        const auto reasoning = reasoning_in(delta);
        const auto& calls = tool_calls_in(delta);
        if (!response_.finish_reason.empty()) {
            if (!content.empty() || !reasoning.empty() || !calls.empty()
                || (!finish_reason.empty() && finish_reason != response_.finish_reason)) {
                throw CompletionError("Received another choice after finish_reason");
            }
            return;
        }
        if (!reasoning.empty()) {
            response_.reasoning_content += reasoning;
            if (callbacks_.on_reasoning) {
                callbacks_.on_reasoning(reasoning);
            }
        }
        if (!content.empty()) {
            response_.content += content;
            if (callbacks_.on_content) {
                callbacks_.on_content(content);
            }
        }
        for (const auto& call : calls) {
            append_tool_delta(call);
            if (callbacks_.on_tool_call_delta) {
                callbacks_.on_tool_call_delta(call);
            }
        }
        response_.finish_reason = finish_reason;
    }

    void append_tool_delta(const Json& delta) {
        const auto index = decode<Json::number_unsigned_t>(delta.at("index"), "tool call index");
        auto& call = calls_[index];
        const auto type = optional_string(delta, "type");
        if (!type.empty() && type != "function") {
            throw CompletionError("Unsupported tool call type: " + type);
        }
        const auto id = optional_string(delta, "id");
        if (!id.empty()) {
            if (!call.id.empty() && call.id != id) {
                throw CompletionError("Tool call ID changed while streaming");
            }
            call.id = id;
        }
        if (delta.contains("function") && !delta.at("function").is_null()) {
            const auto& function = delta.at("function");
            if (!function.is_object()) {
                throw CompletionError("Expected a function object in tool call delta");
            }
            call.name += optional_string(function, "name");
            call.arguments += optional_string(function, "arguments");
        }
    }

    StreamCallbacks callbacks_;
    std::string line_;
    std::string event_;
    std::optional<std::string> data_;
    AssistantResponse response_;
    std::map<Json::number_unsigned_t, ToolCall> calls_;
    bool first_line_;
    bool skip_lf_;
    bool done_;
};

inline Json user_message(const UserInput& input) {
    if (!input.image_url) {
        return {{"role", "user"}, {"content", input.text.value_or("")}};
    }
    Json content = Json::array();
    if (input.text) {
        content.push_back({{"type", "text"}, {"text", *input.text}});
    }
    content.push_back({{"type", "image_url"}, {"image_url", {{"url", *input.image_url}}}});
    return {{"role", "user"}, {"content", std::move(content)}};
}

inline Json assistant_message(const AssistantResponse& response) {
    Json message = {{"role", "assistant"}, {"content", response.content}};
    if (!response.reasoning_content.empty()) {
        message["reasoning_content"] = response.reasoning_content;
    }
    if (!response.tool_calls.empty()) {
        auto calls = Json::array();
        for (const auto& call : response.tool_calls) {
            calls.push_back(call.payload());
        }
        message["tool_calls"] = std::move(calls);
    }
    return message;
}

} // namespace detail

class Conversation {
public:
    explicit Conversation(const Endpoint& endpoint, const std::string& system_prompt,
                          const std::vector<Tool>& tools = {})
        : url_(resolve_chat_completions_url(endpoint.base_url)),
          api_key_(endpoint.api_key), model_(endpoint.model), system_prompt_(system_prompt),
          tools_(Json::array()), messages_() {
        if (api_key_.find_first_of("\r\n") != std::string::npos
            || api_key_.find('\0') != std::string::npos) {
            throw std::invalid_argument("API key must fit on one HTTP header line");
        }
        if (model_.empty()) {
            throw std::invalid_argument("Model ID is required");
        }
        std::set<std::string> names;
        for (const auto& tool : tools) {
            if (tool.name.empty() || !names.insert(tool.name).second) {
                throw std::invalid_argument("Tool names must be nonempty and unique");
            }
            tools_.push_back(tool.payload());
        }
        reset();
    }

    Conversation(const Conversation&) = default;
    Conversation(Conversation&&) noexcept = default;
    Conversation& operator=(const Conversation&) = default;
    Conversation& operator=(Conversation&&) noexcept = default;
    ~Conversation() = default;

    const std::vector<Json>& messages() const noexcept {
        return messages_;
    }

    void set_system_prompt(const std::string& prompt) {
        auto message = Json{{"role", "system"}, {"content", prompt}};
        system_prompt_ = prompt;
        if (messages_.empty()) {
            messages_.push_back(std::move(message));
        } else {
            messages_.front() = std::move(message);
        }
    }

    void reset() {
        messages_ = {Json{{"role", "system"}, {"content", system_prompt_}}};
    }

    void append_user_message(const UserInput& input) {
        messages_.push_back(detail::user_message(input));
    }

    void append_tool_message(const std::string& id, const std::string& content) {
        if (id.empty()) {
            throw std::invalid_argument("Tool result requires a call ID");
        }
        messages_.push_back({{"role", "tool"}, {"tool_call_id", id}, {"content", content}});
    }

    std::size_t append_messages(const Json& transcript) {
        if (!transcript.is_array()) {
            throw std::invalid_argument("Transcript must be a JSON array");
        }
        std::vector<Json> validated;
        for (const auto& message : transcript) {
            const auto role = detail::optional_string(message, "role");
            if (role == "system") {
                continue;
            }
            if (role != "assistant" && role != "user" && role != "tool") {
                throw std::invalid_argument("Transcript message has an invalid role");
            }
            if (role == "tool" && detail::optional_string(message, "tool_call_id").empty()) {
                throw std::invalid_argument("Transcript tool message requires a call ID");
            }
            validated.push_back(message);
        }
        messages_.reserve(messages_.size() + validated.size());
        for (auto& message : validated) {
            messages_.push_back(std::move(message));
        }
        return validated.size();
    }

    AssistantResponse complete(const UserInput& input = {}) {
        return request(input, nullptr);
    }

    AssistantResponse stream(const UserInput& input = {}, const StreamCallbacks& callbacks = {}) {
        return request(input, &callbacks);
    }

private:
    AssistantResponse request(const UserInput& input, const StreamCallbacks* callbacks) {
        std::optional<Json> pending;
        Json payload{{"model", model_}, {"messages", messages_}, {"stream", callbacks != nullptr}};
        if (input.text || input.image_url) {
            pending = detail::user_message(input);
            payload["messages"].push_back(*pending);
        }
        if (!tools_.empty()) {
            payload["tools"] = tools_;
            payload["tool_choice"] = "auto";
        }

        AssistantResponse response;
        if (callbacks) {
            detail::CompletionStream stream(*callbacks);
            try {
                const auto body = detail::post(url_, api_key_, payload, [&](const std::string_view& bytes) {
                    return stream.feed(bytes);
                });
                if (!body.empty()) {
                    detail::check_object(Json::parse(body));
                    throw CompletionError("Expected an SSE response to a streaming request");
                }
                response = stream.finish();
            } catch (const CompletionError& error) {
                if (error.partial_response()) {
                    throw;
                }
                throw CompletionError(error.what(), stream.partial_response());
            } catch (const Json::exception& error) {
                throw CompletionError("Invalid completion stream: " + std::string(error.what()),
                                      stream.partial_response());
            } catch (const std::invalid_argument& error) {
                throw CompletionError("Invalid completion stream: " + std::string(error.what()),
                                      stream.partial_response());
            }
        } else {
            try {
                response = detail::read_response(detail::post(url_, api_key_, payload));
            } catch (const Json::exception& error) {
                throw CompletionError("Invalid completion response: " + std::string(error.what()));
            }
        }

        auto message = detail::assistant_message(response);
        messages_.reserve(messages_.size() + (pending ? 2 : 1));
        if (pending) {
            messages_.push_back(std::move(*pending));
        }
        messages_.push_back(std::move(message));
        return response;
    }

    std::string url_;
    std::string api_key_;
    std::string model_;
    std::string system_prompt_;
    Json tools_;
    std::vector<Json> messages_;
};

} // namespace chat_completions

#endif
