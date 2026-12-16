#pragma once
#include "core.hpp"

struct GenerationOptions {
    std::string_view backend = "cpu";
    U generate = 0;
    U eos = 0;
    const char* logits = nullptr;
    bool benchmark = false;
    std::string_view profile_decode;
    bool profile_prefill = false;
    bool decode_async = false;
    U prefill_chunk = 1;
    U decode_batch = 1;
    U gpu_top_k = 0, seed = 0;
    bool runtime_stats = false;
    std::vector<U> prompt;
};

// A single prompt lineage owns the worker's KV arena. KV rows below a
// checkpoint are immutable. The model supplies the mutable part of a checkpoint.
struct PrefixCache {
    struct Snapshot { U pos; std::vector<float> state; };
    U slots, anchor = 0, tail = 0, stride = 0, hits = 0;
    std::vector<U> prompt;
    std::vector<Snapshot> saved;

    U restore(const GenerationOptions& o, std::span<float> state) {
        if (!slots) return 0;
        auto end = std::mismatch(prompt.begin(), prompt.end(), o.prompt.begin(), o.prompt.end()).first;
        // Recompute the final chunk for logits, keeping chunk boundaries identical.
        U chunk = o.prefill_chunk;
        tail = (U(o.prompt.size()) - 1) / chunk * chunk;
        U limit = std::min(tail, U(end - prompt.begin()));
        while (!saved.empty() && saved.back().pos > limit) saved.pop_back();
        prompt = o.prompt;
        auto eos = std::find(prompt.begin(), prompt.end(), o.eos);
        anchor = eos == prompt.end() ? 0 : U(eos - prompt.begin() + 1) / chunk * chunk;
        stride = std::max(256u, (tail / 3 / chunk + 1) * chunk);
        hits = saved.empty() ? 0 : saved.back().pos;
        if (hits) std::copy(saved.back().state.begin(), saved.back().state.end(), state.begin());
        return hits;
    }

    void save(U pos, std::span<const float> state) {
        if (!slots || pos > tail || (pos != anchor && pos != tail && pos % stride)) return;
        if (saved.size() == slots) {
            auto victim = saved.begin();
            if (slots > 1 && victim->pos == anchor) ++victim;
            saved.erase(victim);
        }
        saved.push_back({pos, std::vector<float>(state.begin(), state.end())});
    }
};

template<class Backend, class State>
void sample_token(Backend& b, const State& s, U out, U pos, U seed) {
    U tiles = (s.vocab_size() + 1023) / 1024;
    if (s.gpu_top_k <= 1) {
        b.run(Op::ArgmaxTiles, {.out=s.argmax_tiles, .x=s.logits, .n=s.vocab_size()}, tiles);
        b.run(Op::ArgmaxFinish, {.out=out, .x=s.logits, .y=s.argmax_tiles, .n=tiles}, 1);
    } else {
        b.run(Op::TopKTiles, {.out=s.argmax_tiles, .x=s.logits, .n=s.vocab_size(), .groups=s.gpu_top_k}, tiles);
        b.run(Op::TopKFinish, {.out=out, .x=s.logits, .y=s.argmax_tiles, .w=seed,
                              .n=tiles * s.gpu_top_k, .p=pos, .groups=s.gpu_top_k}, 1);
    }
}

template<class Backend, class State>
void forward_chunk(Backend& b, const State& s, std::span<const U> tokens,
             U pos, bool output, bool dump = false, U sample_out = 0, U seed = 0,
             bool decoding = false) {
    s.prepare_positions(b.data(), pos, static_cast<U>(tokens.size()));
    b.begin();
    s.encode(b, tokens, pos, output, dump, 0, 0, decoding);
    if (sample_out) sample_token(b, s, sample_out, pos + static_cast<U>(tokens.size()) - 1, seed);
    b.end();
}

template<class Backend, class State>
void decode_batch(Backend& b, const State& s, U token, U pos, U count, U seed) {
    s.prepare_positions(b.data(), pos, count);
    b.data()[s.batch_tokens] = std::bit_cast<float>(token);
    b.begin();
    for (U i = 0; i < count; ++i) {
        s.encode(b, std::span<const U>(&token, 1), pos + i, true, false, s.batch_tokens + i, i, true);
        sample_token(b, s, s.batch_tokens + i + 1, pos + i, seed);
    }
    b.end();
}

// Model state is a compile-time interface. The engine never inspects a model
// config or layer type. Both synchronous and pipelined paths use the same state.
template<class Backend, class State, class Emit, class Cancel>
bool infer(Backend& b, const State& s, const GenerationOptions& o,
           Emit emit_token, Cancel cancelled, bool report_timing, PrefixCache* cache = nullptr) {
    std::ofstream dump;
    if (o.logits) {
        dump.open(o.logits, std::ios::binary);
        if (!dump) throw std::runtime_error("cannot open logits output");
    }
    auto state = s.checkpoint(b.data());
    auto reset = [&] { std::fill(state.begin(), state.end(), 0.0f); };
    U restored = cache ? cache->restore(o, state) : 0;
    if (!restored) reset();
    std::vector<double> token_ms;
    DecodeProfile prefill_profile{.per_op=false, .budget=true, .mode="budget-kernels"};
    DecodeProfile profile{.per_op=o.profile_decode == "ops", .budget=is_budget_profile(o.profile_decode),
                          .mode=o.profile_decode};
    if (o.benchmark) {
        size_t warmup = std::min<size_t>(o.prefill_chunk, o.prompt.size());
        forward_chunk(b, s, std::span(o.prompt).first(warmup), 0, true);
        reset();
        token_ms.reserve(o.generate);
    }
    RuntimeStats prefill_stats, decode_stats;
    double prefill_to_logits_ms = 0;
    auto start = std::chrono::steady_clock::now();
    U token = o.prompt.front();
    U context = U(o.prompt.size()) + o.generate;
    U steps = context - (o.generate > 0 && !o.logits ? 1 : 0);
    bool stopped = false;
    auto emit = [&](double ready_ms) {
        if (o.benchmark) token_ms.push_back(ready_ms);
        emit_token(token);
        stopped = !o.benchmark && s.is_stop(token, o.eos);
        return stopped;
    };
    for (U pos = restored; pos < steps && !stopped && !cancelled();) {
        if (o.runtime_stats) b.stats = pos < o.prompt.size() ? &prefill_stats : &decode_stats;
        if constexpr (requires { b.finish_encoding(); }) {
            if (o.decode_async && pos >= o.prompt.size()) {
                // Prepare read-only RoPE data before either command buffer can access scratch.
                s.prepare_positions(b.data(), pos, steps - pos);
                auto record = [&](U step) {
                    U relative = step - static_cast<U>(o.prompt.size());
                    U input = s.batch_tokens + relative % 2;
                    U output = s.batch_tokens + (relative + 1) % 2;
                    b.begin();
                    s.encode(b, std::span<const U>(&token, 1), step, true, false, input, relative, true);
                    sample_token(b, s, output, step, o.seed);
                    return b.finish_encoding();
                };
                auto pending = record(pos);
                b.submit_async(pending.get());
                for (; pos < steps; ++pos) {
                    auto next = pos + 1 < steps ? record(pos + 1) : decltype(pending){};
                    b.wait(pending.get());
                    U output = s.batch_tokens + (pos - static_cast<U>(o.prompt.size()) + 1) % 2;
                    token = std::bit_cast<U>(b.data()[output]);
                    if (emit(o.benchmark ? elapsed_ms(start) : 0.0) || !next || cancelled()) break;
                    // Keep the prepared step uncommitted until the previous token has passed EOS.
                    pending = std::move(next);
                    b.submit_async(pending.get());
                }
                break;
            }
        }
        if (o.decode_batch > 1 && pos >= o.prompt.size()) {
            U count = std::min(o.decode_batch, steps - pos);
            decode_batch(b, s, token, pos, count, o.seed);
            double ready_ms = elapsed_ms(start);
            for (U i = 1; i <= count && !stopped; ++i) {
                token = std::bit_cast<U>(b.data()[s.batch_tokens + i]);
                emit(ready_ms);
            }
            pos += count;
            continue;
        }
        auto tokens = std::span<const U>(&token, 1);
        if (pos < o.prompt.size())
            tokens = std::span(o.prompt).subspan(pos, std::min<size_t>(o.prefill_chunk, o.prompt.size() - pos));
        U next = pos + static_cast<U>(tokens.size());
        bool last_prompt = next >= o.prompt.size();
        U sample_out = o.gpu_top_k && last_prompt ? s.batch_tokens : 0;
        bool measure_prefill = o.profile_prefill && pos < o.prompt.size();
        b.profile = measure_prefill ? &prefill_profile : !o.profile_decode.empty() && pos >= o.prompt.size() ? &profile : nullptr;
        auto decode_start = b.profile ? Clock::now() : Clock::time_point{};
        forward_chunk(b, s, tokens, pos, last_prompt || o.logits, o.logits != nullptr,
                  sample_out, o.seed, pos >= o.prompt.size());
        if (cache && !last_prompt) cache->save(next, state);
        if (measure_prefill) {
            prefill_profile.wall_ms += elapsed_ms(decode_start);
            prefill_profile.steps += U(tokens.size());
            if constexpr (requires { b.collect_budget(); }) b.collect_budget();
            b.profile = nullptr;
        }
        if (o.benchmark && pos < o.prompt.size() && next == o.prompt.size())
            prefill_to_logits_ms = elapsed_ms(start);
        pos = next;
        const float* logits = b.data() + s.logits;
        if (o.logits) {
            dump.write(reinterpret_cast<const char*>(logits), tokens.size() * s.vocab_size() * sizeof(float));
            if (!dump) throw std::runtime_error("cannot write logits");
            logits += (tokens.size() - 1) * s.vocab_size();
        }
        if (last_prompt && pos < context) {
            auto argmax_start = b.profile ? Clock::now() : Clock::time_point{};
            token = sample_out ? std::bit_cast<U>(b.data()[sample_out])
                               : static_cast<U>(std::max_element(logits, logits + s.vocab_size()) - logits);
            if (b.profile) {
                auto end = Clock::now();
                profile.argmax_ms += std::chrono::duration<double, std::milli>(end - argmax_start).count();
                profile.wall_ms += std::chrono::duration<double, std::milli>(end - decode_start).count();
                ++profile.steps;
            }
            emit(o.benchmark ? elapsed_ms(start) : 0.0);
            if constexpr (requires { b.collect_budget(); }) {
                if (b.profile && profile.budget) b.collect_budget();
            }
        }
    }
    if (o.logits) {
        dump.close();
        if (!dump) throw std::runtime_error("cannot finish logits output");
    }
    std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    if (report_timing) std::cerr << o.backend << ": " << elapsed.count() << " s\n";
    if (o.profile_prefill) prefill_profile.print(true, true);
    if (!o.profile_decode.empty()) profile.print(o.backend == "metal");
    if (o.benchmark) {
        rusage usage{};
        auto rss = getrusage(RUSAGE_SELF, &usage) == 0 ? uint64_t(usage.ru_maxrss) : 0;
#ifndef __APPLE__
        rss *= 1024;
#endif
        std::cerr << "BENCH {\"peak_rss_bytes\":" << rss << ",\"scratch_bytes\":"
                  << uint64_t(s.size) * sizeof(float) << ",\"prefill_to_logits_ms\":" << prefill_to_logits_ms;
        if (o.runtime_stats) {
            std::cerr << ",\"runtime_stats\":{\"prefill\":";
            prefill_stats.print(std::cerr);
            std::cerr << ",\"decode\":";
            decode_stats.print(std::cerr);
            std::cerr << '}';
        }
        std::cerr << ",\"token_ms\":[";
        for (size_t i = 0; i < token_ms.size(); ++i)
            std::cerr << (i ? "," : "") << token_ms[i];
        std::cerr << "]}\n";
    }
    return stopped;
}

template<class Backend, class State>
void infer(Backend& b, const State& s, const GenerationOptions& o) {
    infer(b, s, o, [](U token) { std::cout << token << '\n'; }, [] { return false; }, true);
}
