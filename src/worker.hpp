#pragma once
#include "runtime.hpp"

static U number(std::string_view arg) {
    U result;
    auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), result);
    if (ec != std::errc{} || end != arg.data() + arg.size())
        throw std::runtime_error("invalid integer: " + std::string(arg));
    return result;
}

struct WorkerInput {
    std::string buffered;

    bool ready() const {
        if (buffered.find('\n') != std::string::npos) return true;
        pollfd input{STDIN_FILENO, POLLIN, 0};
        int result;
        do { result = poll(&input, 1, 0); } while (result < 0 && errno == EINTR);
        if (result < 0) throw std::runtime_error("worker input poll failed");
        return result > 0;
    }

    bool line(std::string& out) {
        size_t end;
        while ((end = buffered.find('\n')) == std::string::npos) {
            char chunk[16384];
            ssize_t size;
            do { size = read(STDIN_FILENO, chunk, sizeof(chunk)); } while (size < 0 && errno == EINTR);
            if (size < 0) throw std::runtime_error("worker input read failed");
            if (size == 0) return false;
            buffered.append(chunk, size);
        }
        out.assign(buffered, 0, end);
        buffered.erase(0, end + 1);
        return true;
    }
};

template<class Backend, class State>
void worker_loop(Backend& backend, const State& state, GenerationOptions options, U slots, bool metrics) {
    if (slots > 8) throw std::runtime_error("prefix cache supports at most 8 snapshots");
    PrefixCache cache{.slots=slots};
    options.prompt = {0};
    options.generate = 1;
    infer(backend, state, options, [](U) {}, [] { return false; }, false);
    std::cout << "ready" << std::endl;

    // One request line contains max_tokens, EOS, then prompt IDs. The caller can send
    // a separate cancel line and must consume the terminal line before submitting more work.
    WorkerInput input;
    std::string line;
    while (input.line(line)) {
        if (line == "cancel") continue;  // Cancellation can race with natural completion.
        std::istringstream request(line);
        if (!(request >> options.generate >> options.eos) || options.generate == 0 || options.eos >= state.vocab_size())
            throw std::runtime_error("invalid worker generation parameters");
        options.prompt.clear();
        std::string field;
        while (request >> field) {
            U token = number(field);
            if (token >= state.vocab_size()) throw std::runtime_error("worker token exceeds vocabulary");
            options.prompt.push_back(token);
        }
        size_t context = options.prompt.size() + size_t(options.generate);
        if (options.prompt.empty() || context > state.capacity)
            throw std::runtime_error("worker request exceeds context or has an empty prompt");

        bool cancelled = false;
        auto check_cancel = [&] {
            if (!input.ready()) return false;
            if (input.line(line) && line != "cancel")
                throw std::runtime_error("expected worker cancellation");
            cancelled = true;
            return true;
        };
        auto start = Clock::now();
        bool first = true;
        auto output = [&](U token) {
            if (first && metrics)
                std::cout << "prefill " << cache.hits << ' ' << elapsed_ms(start) << '\n';
            first = false;
            std::cout << token << std::endl;
        };
        bool stopped = infer(backend, state, options, output, check_cancel, false, &cache);
        std::cout << (cancelled ? "cancelled" : stopped ? "stop" : "length") << std::endl;
    }
}
