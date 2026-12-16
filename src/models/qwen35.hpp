#pragma once
#include "../core.hpp"

namespace qwen35 {

constexpr U default_eos = 248046;

struct Config {
    U dim, ff, layers, heads, kv_heads, head, vocab, context;
    WeightFormat weight_format;
    U rotary, linear_kh, linear_vh, linear_kd, linear_vd, conv, full_mask;
    float eps, theta;
    bool quantized() const { return weight_format != WeightFormat::BF16; }
    bool planar_q8() const { return weight_format == WeightFormat::Q8Planar; }
    bool int4() const { return weight_format >= WeightFormat::Int4Head4; }
    U group64_bits(bool tied) const { return tied ? 4 + 2 * (U(weight_format) - U(WeightFormat::Int4Head4)) : 4; }
    uint64_t matrix_bytes(uint64_t elements, bool tied) const {
        if (int4()) return elements / 64 * (8 * group64_bits(tied) + 4);
        return quantized() ? elements / 32 * 36 : elements * 2;
    }
    bool full(U layer) const { return (full_mask >> layer) & 1; }
    U linear_k() const { return linear_kh * linear_kd; }
    U linear_v() const { return linear_vh * linear_vd; }
    U mixed() const { return 2 * linear_k() + linear_v(); }
    U qdim() const { return heads * head; }
    U kvdim() const { return kv_heads * head; }
};
static_assert(sizeof(Config) == 72);

struct Layer {
    U input, q, k, v, qnorm, knorm, o, post, gate, up, down;
    U mixed, z, beta, decay, conv, dt, log_a, delta_norm;
};

struct Model {
    Mapping file;
    Config c{};
    U embedding, output_head, norm;
    std::vector<Layer> layers;
    std::vector<std::pair<U, U>> planar_slices;
    bool joined_q8 = false;

    explicit Model(const char* path) : file(path) {
        if (file.size < 96 || file.size > UINT32_MAX)
            throw std::runtime_error("invalid text weight file size");
        const bool int4_head = std::memcmp(file.data, "QW35TX03", 8) == 0;
        joined_q8 = int4_head || std::memcmp(file.data, "QW35TX02", 8) == 0;
        if (!joined_q8 && std::memcmp(file.data, "QW35TX01", 8))
            throw std::runtime_error("unknown Qwen text weight format");
        std::memcpy(&c, file.data + 8, sizeof(c));
        if (!c.dim || c.dim > 4096 || !c.ff || c.ff > 16384 ||
            !c.layers || c.layers > 32 || !c.heads || c.heads > 32 ||
            !c.kv_heads || c.heads % c.kv_heads || !c.head || c.head > 256 ||
            !c.rotary || c.rotary > c.head || c.rotary % 2 ||
            !c.linear_kh || !c.linear_vh || c.linear_vh > 32 || c.linear_vh % c.linear_kh ||
            !c.linear_kd || c.linear_kd > 256 || !c.linear_vd || c.linear_vd > 256 ||
            !c.conv || c.conv > 32 || !c.vocab || c.vocab > 300000 || !c.context ||
            c.context > 262144 || c.weight_format > WeightFormat::Int4Head8 ||
            (joined_q8 && !c.planar_q8()) || !std::isfinite(c.eps) ||
            !std::isfinite(c.theta) || c.eps <= 0 || c.theta <= 0)
            throw std::runtime_error("invalid model configuration");

        size_t offset = 96;
        auto tensor = [&](U rows, U cols, bool matrix = true, U element_size = 2, bool tied = false) -> U {
            offset = (offset + 15) & ~size_t(15);
            size_t start = offset;
            if (matrix && c.quantized()) {
                if (cols % (c.int4() ? 64 : 32))
                    throw std::runtime_error("matrix width must be divisible by the quantization group size");
                offset += c.matrix_bytes(uint64_t(rows) * cols, tied);
            } else {
                offset += size_t(rows) * cols * element_size;
            }
            if (offset > file.size) throw std::runtime_error("truncated model");
            return static_cast<U>(start);
        };
        auto projections = [&](std::initializer_list<std::pair<U*, U>> parts) {
            if (!joined_q8) {
                for (auto [destination, rows] : parts) *destination = tensor(rows, c.dim);
                return;
            }
            U total_rows = 0;
            for (auto part : parts) total_rows += part.second;
            U base = tensor(total_rows, c.dim);
            U first = 0;
            for (auto [destination, rows] : parts) {
                *destination = base + first;
                planar_slices.emplace_back(*destination, base + total_rows * c.dim + first / 8);
                first += rows * c.dim;
            }
        };
        embedding = tensor(c.vocab, c.dim, true, 2, true);
        for (U i = 0; i < c.layers; ++i) {
            Layer l{};
            l.input = tensor(1, c.dim, false, 4);
            if (c.full(i)) {
                projections({{&l.q, 2 * c.qdim()}, {&l.k, c.kvdim()}, {&l.v, c.kvdim()}});
                l.qnorm = tensor(1, c.head, false, 4);
                l.knorm = tensor(1, c.head, false, 4);
                l.o = tensor(c.dim, c.qdim());
            } else {
                projections({{&l.mixed, c.mixed()}, {&l.z, c.linear_v()},
                             {&l.beta, c.linear_vh}, {&l.decay, c.linear_vh}});
                l.conv = tensor(c.mixed(), c.conv, false, 4);
                l.dt = tensor(1, c.linear_vh, false, 4);
                l.log_a = tensor(1, c.linear_vh, false, 4);
                l.delta_norm = tensor(1, c.linear_vd, false, 4);
                l.o = tensor(c.dim, c.linear_v());
            }
            l.post = tensor(1, c.dim, false, 4);
            projections({{&l.gate, c.ff}, {&l.up, c.ff}});
            l.down = tensor(c.dim, c.ff);
            layers.push_back(l);
        }
        norm = tensor(1, c.dim, false, 4);
        output_head = embedding;
        if (int4_head) {
            if (c.dim % 64) throw std::runtime_error("invalid INT4 head width");
            offset = (offset + 15) & ~size_t(15);
            output_head = static_cast<U>(offset);
            offset += size_t(c.vocab) * c.dim / 64 * 36;
        }
        if (offset != file.size) throw std::runtime_error("unexpected trailing model data");
    }

    WeightView weights() const {
        return {file, embedding, output_head, c.quantized(), c.planar_q8(), c.int4(),
                c.int4() ? c.group64_bits(true) : 0u};
    }

    U scale_offset(U weights) const {
        auto it = std::lower_bound(planar_slices.begin(), planar_slices.end(), weights,
                                   [](const auto& slice, U offset) { return slice.first < offset; });
        return it != planar_slices.end() && it->first == weights ? it->second : 0;
    }
};

struct State {
    const Model& model;
    const U capacity; // Fixed per-layer KV stride for the entire session.

    U vocab_size() const { return model.c.vocab; }
    bool is_stop(U token, U eos) const {
        return token == eos || (vocab_size() == 248320 && token == 248044);
    }

    // KV is append-only. Only the in-place convolution and GDN state is copied.
    std::span<float> checkpoint(float* arena) const {
        return {arena + history, size - history};
    }

    U x, norm, q, k, v, att, delta, gate, up, cos, sin, scores, keys, values, logits, size;
    U packed_q, attention_gate, mixed, z, beta, decay, delta_gate, history, recurrent;
    U batch_tokens = 0, argmax_tiles = 0;
    U attention_partials = 0, partial_queries = 1;
    U gpu_top_k;
    bool block_gdn, single_gdn;
    std::vector<float> inv_freq;

    State(const Model& model, U context, U chunk, bool dump, bool block_gdn, bool single_gdn, U decode_batch = 1,
          U gpu_top_k = 0, U decode_rope_slots = 0, bool flash_decode = false)
        : model(model), capacity(context), gpu_top_k(gpu_top_k), block_gdn(block_gdn), single_gdn(single_gdn), inv_freq(model.c.rotary / 2) {
        const auto& c = model.c;
        size_t next = 0;
        auto alloc = [&](size_t count) {
            size_t start = next;
            next += count;
            if (next > UINT32_MAX) throw std::runtime_error("scratch buffer too large");
            return static_cast<U>(start);
        };
        auto rows = [&](U width) { return alloc(size_t(width) * chunk); };
        x = rows(c.dim); norm = rows(c.dim);
        q = rows(c.qdim()); packed_q = rows(2 * c.qdim()); k = rows(c.kvdim()); v = rows(c.kvdim());
        att = rows(std::max(c.qdim(), c.linear_v())); delta = rows(c.dim);
        gate = rows(c.ff); up = rows(c.ff);
        attention_gate = rows(c.qdim());
        mixed = rows(c.mixed()); z = rows(c.linear_v());
        beta = rows(c.linear_vh); decay = rows(c.linear_vh); delta_gate = alloc(size_t(2) * c.linear_vh * (block_gdn ? chunk : 1));
        size_t rope_slots = size_t(std::max({chunk, decode_batch, decode_rope_slots})) * (c.rotary / 2);
        cos = alloc(rope_slots); sin = alloc(rope_slots);
        if (decode_batch > 1 || gpu_top_k) {
            batch_tokens = alloc(decode_batch + 1);
            argmax_tiles = alloc(size_t((c.vocab + 1023) / 1024) * std::max(1u, gpu_top_k));
        }
        scores = alloc(size_t(c.heads) * context);
        U full_count = 0;
        for (U i = 0; i < c.layers; ++i) full_count += c.full(i);
        size_t cache = size_t(full_count) * context * c.kvdim();
        keys = alloc(cache); values = alloc(cache);
        if (flash_decode && full_count && context >= flash_decode_min_positions) {
            size_t tiles = (context + attention_tile_positions - 1) / attention_tile_positions;
            // Bound the shared split/merge workspace even at the maximum context.
            partial_queries = std::min(chunk, U(4096 / tiles));
            attention_partials = alloc(tiles * partial_queries * c.heads * (c.head + 2));
        }
        logits = alloc(size_t(c.vocab) * (dump ? chunk : 1));
        history = alloc(size_t(c.layers - full_count) * c.mixed() * c.conv);
        recurrent = alloc(size_t(c.layers - full_count) * c.linear_v() * c.linear_kd);
        size = static_cast<U>(next);
        for (U j = 0; j < c.rotary / 2; ++j)
            inv_freq[j] = 1.0f / std::pow(c.theta, float(2 * j) / c.rotary);
    }

    void prepare_positions(float* scratch, U pos, U count) const {
        U half = static_cast<U>(inv_freq.size());
        for (U t = 0; t < count; ++t) {
            for (U j = 0; j < half; ++j) {
                float angle = float(pos + t) * inv_freq[j];
                scratch[cos + t * half + j] = std::cos(angle);
                scratch[sin + t * half + j] = std::sin(angle);
            }
        }
    }

    template<class Backend>
    void encode(Backend& b, std::span<const U> tokens,
                U pos, bool output, bool dump, U gpu_token = 0, U rope_slot = 0,
                bool decoding = false) const {
        const auto& c = model.c;
        U count = static_cast<U>(tokens.size()), half = c.rotary / 2;
        bool joined = model.joined_q8 && b.q8_fast && count == 1;
        bool fused = b.fuse_decode && count == 1;
        bool split_attention = fused && attention_partials && pos + 1 >= flash_decode_min_positions &&
                               (decoding || dump || pos >= 512);
        // Single-token projections occupy a compact view of the chunk-sized workspace.
        U k = count == 1 ? packed_q + 2 * c.qdim() : this->k;
        U v = count == 1 ? k + c.kvdim() : this->v;
        U up = count == 1 ? gate + c.ff : this->up;
        U z = count == 1 ? mixed + c.mixed() : this->z;
        U beta = count == 1 ? z + c.linear_v() : this->beta;
        U decay = count == 1 ? beta + c.linear_vh : this->decay;
        auto mv = [&](U out, U in, U w, U rows, U cols, bool finish_group = true, bool whole_plane = false) {
            U scales = model.joined_q8 && !whole_plane ? model.scale_offset(w) : 0;
            b.run(Op::Matvec, {.out=out, .x=in, .w=w, .n=cols, .scale_offset=scales}, rows, finish_group);
        };
        auto project = [&](U out, U in, U w, U rows, U cols, bool finish_group = true) {
            if (count == 1) mv(out, in, w, rows, cols, finish_group);
            else {
                U scales = model.joined_q8 ? model.scale_offset(w) : 0;
                b.run(Op::Matmul, {.out=out, .x=in, .w=w, .n=cols, .p=count, .scale_offset=scales},
                      rows, finish_group);
            }
        };
        auto rms = [&](U out, U in, U w, U rows, U cols) {
            b.run(Op::Norm, {.out=out, .x=in, .w=w, .n=cols, .p=1, .eps=c.eps}, rows);
        };
        auto residual_norm = [&](U w) {
            b.run(Op::ResidualNorm, {.out=norm, .x=x, .y=delta, .w=w, .n=c.dim, .eps=c.eps}, 1);
        };
        auto rope = [&](U out, U heads) {
            U offset = rope_slot * half;
            b.run(Op::Rope, {.out=out, .x=cos + offset, .y=sin + offset,
                            .n=c.rotary, .p=count > 1 ? heads : 0, .stride=c.head}, count * heads * half);
        };

        for (U t = 0; t < count; ++t)
            b.run(Op::Embed, {.out=x + t * c.dim, .y=gpu_token, .w=model.embedding,
                             .n=c.dim, .p=tokens[t], .groups=gpu_token != 0, .aux=c.vocab}, c.dim);
        U full_index = 0, linear_index = 0;
        for (U i = 0; i < c.layers; ++i) {
            const auto& l = model.layers[i];
            if (fused && i) residual_norm(l.input);
            else rms(norm, x, l.input, count, c.dim);
            if (c.full(i)) {
                // The three projections only read norm and write disjoint slices.
                if (joined) {
                    mv(packed_q, norm, l.q, 2 * (c.qdim() + c.kvdim()), c.dim, true, true);
                } else {
                    project(packed_q, norm, l.q, 2 * c.qdim(), c.dim, false);
                    project(k, norm, l.k, c.kvdim(), c.dim, false);
                    project(v, norm, l.v, c.kvdim(), c.dim);
                }
                U key = keys + full_index * capacity * c.kvdim();
                U value = values + full_index * capacity * c.kvdim();
                ++full_index;
                U groups = c.heads / c.kv_heads;
                if (split_attention || (fused && pos < 512)) {
                    U rope_offset = rope_slot * half, cache_row = pos * c.kvdim();
                    b.run(Op::AttentionPrep, {.out=q, .x=packed_q, .y=key + cache_row, .w=l.qnorm, .n=c.head,
                                              .p=c.heads, .groups=c.kv_heads, .stride=c.rotary, .aux=l.knorm,
                                              .tokens=cos + rope_offset, .eps=c.eps, .scratch0=sin + rope_offset,
                                              .scratch1=value + cache_row, .scratch2=k}, c.heads + c.kv_heads);
                    if (split_attention) {
                        U tiles = pos / attention_tile_positions + 1;
                        b.run(Op::AttentionSplit, {.out=attention_partials, .x=q, .y=key, .n=c.head, .p=pos + 1,
                                                   .groups=groups, .stride=c.kvdim(), .aux=tiles, .scratch0=value},
                              c.heads * tiles);
                        b.run(Op::AttentionMerge, {.out=att, .x=attention_partials, .y=packed_q, .n=c.head, .p=tiles}, c.heads);
                    } else {
                        b.run(Op::AttentionStep, {.out=att, .x=q, .y=key, .n=c.head, .p=pos + 1, .groups=groups,
                                                  .stride=c.kvdim(), .scratch0=value, .scratch1=packed_q}, c.heads);
                    }
                } else {
                    b.run(Op::Copy, {.out=q, .x=packed_q, .n=c.head, .stride=2 * c.head}, count * c.qdim());
                    b.run(Op::Copy, {.out=attention_gate, .x=packed_q + c.head, .n=c.head,
                                     .stride=2 * c.head}, count * c.qdim());
                    rms(q, q, l.qnorm, count * c.heads, c.head);
                    rms(k, k, l.knorm, count * c.kv_heads, c.head);
                    rope(q, c.heads);
                    rope(k, c.kv_heads);

                    b.run(Op::Copy, {.out=key + pos * c.kvdim(), .x=k}, count * c.kvdim());
                    b.run(Op::Copy, {.out=value + pos * c.kvdim(), .x=v}, count * c.kvdim());
                    // Always tile full chunks. Short tails can use the single-pass kernel.
                    if (count > 1 && b.fuse_decode && attention_partials &&
                        (pos + count > 512 || count == max_prefill_chunk)) {
                        for (U t = 0; t < count; t += partial_queries) {
                            U rows = std::min(partial_queries, count - t);
                            U tiles = (pos + t + rows + attention_tile_positions - 1) / attention_tile_positions;
                            b.run(Op::AttentionSplit, {.out=attention_partials, .x=q + t * c.qdim(), .y=key,
                                  .n=c.head, .p=pos + t + 1, .groups=groups, .stride=c.kvdim(), .aux=tiles,
                                  .tokens=c.heads, .scratch0=value}, rows * c.heads * tiles);
                            b.run(Op::AttentionMerge, {.out=att + t * c.qdim(), .x=attention_partials,
                                  .y=attention_gate + t * c.qdim(), .n=c.head, .p=tiles, .tokens=c.heads},
                                  rows * c.heads);
                        }
                    } else if (count > 1 && b.fuse_decode && pos + count <= 512) {
                        b.run(Op::AttentionStep, {.out=att, .x=q, .y=key, .n=c.head, .p=pos + 1,
                                                  .groups=groups, .stride=c.kvdim(), .aux=c.heads,
                                                  .tokens=count, .scratch0=value, .scratch1=attention_gate}, count * c.heads);
                    } else {
                        for (U t = 0; t < count; ++t) {
                            // K/V for the entire block are present, so cap each query at its own position.
                            U causal = pos + t + 1;
                            b.run(Op::Scores, {.out=scores, .x=q + t * c.qdim(), .y=key,
                                               .n=c.head, .p=causal, .groups=groups, .stride=c.kvdim()},
                                  c.heads * causal);
                            b.run(Op::Softmax, {.out=scores, .n=causal}, c.heads);
                            b.run(Op::Context, {.out=att + t * c.qdim(), .x=scores, .y=value,
                                                .n=c.head, .p=causal, .groups=groups, .stride=c.kvdim()}, c.qdim());
                        }
                        b.run(Op::SigmoidGate, {.out=att, .x=attention_gate}, count * c.qdim());
                    }
                }
                project(delta, att, l.o, c.dim, c.qdim());
            } else {
                if (joined) {
                    mv(mixed, norm, l.mixed, c.mixed() + c.linear_v() + 2 * c.linear_vh, c.dim, true, true);
                } else {
                    project(mixed, norm, l.mixed, c.mixed(), c.dim, false);
                    project(z, norm, l.z, c.linear_v(), c.dim, false);
                    project(beta, norm, l.beta, c.linear_vh, c.dim, false);
                    project(decay, norm, l.decay, c.linear_vh, c.dim);
                }
                U conv_history = history + linear_index * c.mixed() * c.conv;
                U state = recurrent + linear_index * c.linear_v() * c.linear_kd;
                if (fused && c.linear_vd % 32 == 0 && !single_gdn) {
                    b.run(Op::ConvNorm, {.out=mixed, .y=conv_history, .w=l.conv, .n=c.conv, .p=c.linear_kd,
                                         .groups=2 * c.linear_kh, .stride=c.linear_vd, .eps=1e-6f},
                          2 * c.linear_kh + c.linear_vh);
                    b.run(Op::DeltaGates, {.out=att, .x=mixed, .y=decay, .w=l.dt, .n=c.linear_kd,
                                           .p=c.linear_vd, .groups=c.linear_vh / c.linear_kh, .stride=c.linear_k(),
                                           .aux=state, .scratch0=beta, .scratch1=l.log_a}, c.linear_v());
                } else if (block_gdn && count > 1) {
                    b.run(Op::Conv, {.out=mixed, .y=conv_history, .w=l.conv, .n=c.conv, .tokens=count}, c.mixed());
                    b.run(Op::L2, {.out=mixed, .n=c.linear_kd, .p=2 * c.linear_kh,
                                  .stride=c.mixed(), .eps=1e-6f}, count * 2 * c.linear_kh);
                    b.run(Op::Decay, {.out=delta_gate, .x=decay, .y=beta, .w=l.dt,
                                      .p=c.linear_vh, .aux=l.log_a}, count * c.linear_vh);
                    b.run(Op::DeltaBlock, {.out=att, .x=mixed, .y=delta_gate, .n=c.linear_kd,
                                           .p=c.linear_vd, .groups=c.linear_vh / c.linear_kh,
                                           .stride=c.linear_k(), .aux=state, .tokens=count}, c.linear_v());
                } else {
                    for (U t = 0; t < count; ++t) {
                        U qkv = mixed + t * c.mixed();
                        b.run(Op::Conv, {.out=qkv, .y=conv_history, .w=l.conv, .n=c.conv}, c.mixed());
                        b.run(Op::L2, {.out=qkv, .n=c.linear_kd, .p=2 * c.linear_kh,
                                      .stride=c.mixed(), .eps=1e-6f}, 2 * c.linear_kh);
                        b.run(Op::Decay, {.out=delta_gate, .x=decay + t * c.linear_vh,
                                          .y=beta + t * c.linear_vh, .w=l.dt, .p=c.linear_vh,
                                          .aux=l.log_a}, c.linear_vh);
                        b.run(single_gdn ? Op::DeltaBlock : Op::Delta,
                              {.out=att + t * c.linear_v(), .x=qkv, .y=delta_gate, .n=c.linear_kd,
                               .p=c.linear_vd, .groups=c.linear_vh / c.linear_kh,
                               .stride=c.linear_k(), .aux=state, .tokens=1}, c.linear_v());
                    }
                }
                ++linear_index;
                b.run(Op::Norm, {.out=att, .x=att, .y=z, .w=l.delta_norm, .n=c.linear_vd,
                                 .groups=1, .eps=c.eps}, count * c.linear_vh);
                project(delta, att, l.o, c.dim, c.linear_v());
            }
            if (fused) residual_norm(l.post);
            else {
                b.run(Op::Add, {.out=x, .x=delta}, count * c.dim);
                rms(norm, x, l.post, count, c.dim);
            }
            if (b.q8_fused_mlp && count == 1) {
                b.run(Op::FusedMlp, {.out=gate, .x=norm, .w=l.gate, .n=c.dim, .aux=l.up}, c.ff);
            } else {
                if (joined) mv(gate, norm, l.gate, 2 * c.ff, c.dim, true, true);
                else {
                    project(gate, norm, l.gate, c.ff, c.dim, false);
                    project(up, norm, l.up, c.ff, c.dim);
                }
                b.run(Op::SwiGLU, {.out=gate, .x=up}, count * c.ff);
            }
            project(delta, gate, l.down, c.dim, c.ff);
            if (!fused || (i + 1 == c.layers && !output))
                b.run(Op::Add, {.out=x, .x=delta}, count * c.dim);
        }
        if (output) {
            for (U t = dump ? 0 : count - 1; t < count; ++t) {
                if (fused) residual_norm(model.norm);
                else rms(norm, x + t * c.dim, model.norm, 1, c.dim);
                if (b.profile) b.begin_lm_head();
                U out = logits + (dump ? t * c.vocab : 0);
                if (b.q8_lm_head_split)
                    b.run(Op::SplitMatvec, {.out=out, .x=norm, .w=model.embedding, .n=c.dim}, c.vocab);
                else
                    mv(out, norm, model.output_head, c.vocab, c.dim);
            }
        }
    }
};

} // namespace qwen35
