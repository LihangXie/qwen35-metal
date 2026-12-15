#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <poll.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

using U = uint32_t;
constexpr U max_prefill_chunk = 32;
constexpr U attention_tile_positions = 64;
constexpr U flash_decode_min_positions = 256;

struct Mapping {
    const uint8_t* data;
    size_t size;
    size_t mapped;
    explicit Mapping(const char* path) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error(std::string("cannot open ") + path);
        struct stat st{};
        if (fstat(fd, &st) || st.st_size < 64) {
            close(fd);
            throw std::runtime_error("invalid model file");
        }
        size = st.st_size;
        size_t page = getpagesize();
        mapped = (size + page - 1) / page * page;
        void* ptr = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed");
        data = static_cast<const uint8_t*>(ptr);
    }
    ~Mapping() { munmap(const_cast<uint8_t*>(data), mapped); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};

enum class WeightFormat : U { BF16, Q8, Q8Planar, Int4Head4, Int4Head6, Int4Head8 };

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

    U scale_offset(U weights) const {
        auto it = std::lower_bound(planar_slices.begin(), planar_slices.end(), weights,
                                   [](const auto& slice, U offset) { return slice.first < offset; });
        return it != planar_slices.end() && it->first == weights ? it->second : 0;
    }
};

enum class Op { Embed, Matvec, Norm, Rope, Copy, Scores, Softmax, Context, Add, SwiGLU, SigmoidGate, Conv, L2, Decay, Delta, Matmul, DeltaBlock, FusedMlp, SplitMatvec, PlanarSimdMatvec, ArgmaxTiles, ArgmaxFinish, Bf16SimdMatvec, TopKTiles, TopKFinish,
                ResidualNorm, AttentionPrep, AttentionStep, ConvNorm, DeltaGates, AttentionSplit, AttentionMerge, Count };

static bool is_budget_profile(std::string_view mode) {
    return mode == "budget" || mode == "budget-detail" || mode == "budget-kernels";
}
using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct RuntimeStats {
    uint64_t command_buffers = 0, dispatches = 0, syncs = 0, barriers = 0, gpu_timed_buffers = 0;
    double encode_ms = 0, wait_ms = 0, gpu_ms = 0;

    void print(std::ostream& out) const {
        out << "{\"command_buffers\":" << command_buffers << ",\"dispatches\":" << dispatches
            << ",\"syncs\":" << syncs << ",\"barriers\":" << barriers
            << ",\"gpu_timed_buffers\":" << gpu_timed_buffers << ",\"encode_ms\":" << encode_ms
            << ",\"wait_ms\":" << wait_ms << ",\"gpu_ms\":" << gpu_ms << '}';
    }
};

struct DecodeProfile {
    bool per_op;
    bool budget;
    std::string_view mode;
    U steps = 0;
    U sampled_passes = 0;
    double layers_ms = 0, lm_head_ms = 0, argmax_ms = 0, wall_ms = 0;
    double gpu_ms = 0, body_gemv_ms = 0, counter_read_ms = 0;
    double gdn_ms = 0, attention_ms = 0, misc_ms = 0;
    std::array<double, size_t(Op::Count)> op_ms{};
    std::array<U, size_t(Op::Count)> op_calls{};

    void add(Op op, bool lm_head, double ms) {
        if (lm_head) {
            lm_head_ms += ms;
        } else {
            layers_ms += ms;
            if (per_op && op != Op::Count) {
                op_ms[size_t(op)] += ms;
                ++op_calls[size_t(op)];
            }
        }
    }

    bool detailed_budget() const { return budget && mode != "budget"; }
    bool kernel_passes() const { return mode == "budget-kernels"; }

    void print(bool metal, bool prefill = false) const {
        constexpr const char* names[] = {
            "embed", "gemv", "norm", "rope", "copy", "scores", "softmax", "context",
            "add", "swiglu", "sigmoid_gate", "conv", "l2", "decay", "delta", "gemm", "delta_block", "fused_mlp", "split_gemv", "planar_simd_gemv", "argmax_tiles", "argmax_finish", "bf16_simd_gemv", "topk_tiles", "topk_finish",
            "residual_norm", "attention_prep", "attention_step", "delta_conv_norm", "delta_recur_gates",
            "attention_split", "attention_merge"
        };
        static_assert(std::size(names) == size_t(Op::Count));
        const char* timing = budget ? "gpu_compute_pass_counters" : metal ? "gpu_command_buffer" : "cpu_clock";
        std::cerr << (prefill ? "PREFILL_PROFILE " : "PROFILE ") << "{\"timing\":\"" << timing << "\",\"mode\":\"" << mode
                  << "\",\"steps\":" << steps << ",\"wall_ms\":" << wall_ms
                  << ",\"lm_head_ms\":" << lm_head_ms << ",\"argmax_ms\":" << argmax_ms;
        if (budget) {
            double other_ms = gpu_ms - lm_head_ms - body_gemv_ms;
            std::cerr << ",\"gpu_ms\":" << gpu_ms << ",\"host_ms\":" << wall_ms - gpu_ms
                      << (prefill ? ",\"body_projection_ms\":" : ",\"body_gemv_ms\":") << body_gemv_ms << ",\"gpu_other_ms\":" << other_ms
                      << ",\"counter_read_ms\":" << counter_read_ms;
            if (detailed_budget())
                std::cerr << ",\"gdn_ms\":" << gdn_ms << ",\"full_attention_ms\":" << attention_ms
                          << ",\"misc_ms\":" << misc_ms
                          << ",\"between_pass_ms\":" << other_ms - gdn_ms - attention_ms - misc_ms
                          << ",\"sampled_passes\":" << sampled_passes;
        } else {
            std::cerr << ",\"layer_ms\":" << layers_ms;
        }
        std::cerr << ",\"ops\":{";
        bool first = true;
        for (size_t i = 0; i < op_calls.size(); ++i) {
            if (!op_calls[i]) continue;
            std::cerr << (first ? "" : ",") << '"' << names[i] << "\":{\"calls\":" << op_calls[i]
                      << ",\"ms\":" << op_ms[i] << "}";
            first = false;
        }
        std::cerr << "}}\n";
    }
};

// Scratch offsets are in floats, weight offsets in bytes.
struct Args {
    U out = 0, x = 0, y = 0, w = 0, n = 0, count = 0, p = 0, groups = 0, stride = 0;
    U aux = 0, tokens = 0;
    float eps = 0;
    U scale_offset = 0, scratch0 = 0, scratch1 = 0, scratch2 = 0;
};
static_assert(sizeof(Args) == 64);

static float bf16(const uint8_t* weights, size_t index) {
    uint16_t bits;
    std::memcpy(&bits, weights + 2 * index, 2);
    return std::bit_cast<float>(U(bits) << 16);
}

static float fp32(const uint8_t* weights, size_t index) {
    float value;
    std::memcpy(&value, weights + sizeof(float) * index, sizeof(float));
    return value;
}

static float group64_weight(const uint8_t* w, size_t i, size_t elements, U bits) {
    int value;
    if (bits == 8) {
        value = std::bit_cast<int8_t>(w[i]);
    } else {
        U code = (w[i / 2] >> (4 * (i % 2))) & 15;
        if (bits == 6) code |= ((w[elements / 2 + i / 4] >> (2 * (i % 4))) & 3) << 4;
        value = int(code) - (1 << (bits - 1));
    }
    return fp32(w + elements / 8 * bits, i / 64) * float(value);
}

static float silu(float x) { return x / (1.0f + std::exp(-x)); }

struct Cpu {
    static constexpr bool q8_fused_mlp = false;
    static constexpr bool q8_lm_head_split = false;
    static constexpr bool q8_fast = false;
    static constexpr bool fuse_decode = false;
    RuntimeStats* stats = nullptr;
    const Model& model;
    std::vector<float> scratch;
    DecodeProfile* profile = nullptr;
    bool lm_head = false;
    Cpu(const Model& model, U size) : model(model), scratch(size) {}
    float* data() { return scratch.data(); }
    void begin() { lm_head = false; }
    void begin_lm_head() { lm_head = true; }
    void end() {}

    void run(Op op, Args a, U count, bool = true) {
        if (profile) {
            auto start = Clock::now();
            run_op(op, a, count);
            profile->add(op, lm_head, elapsed_ms(start));
        } else {
            run_op(op, a, count);
        }
    }

    void run_op(Op op, Args a, U count) {
        float* out = data() + a.out;
        const float* x = data() + a.x;
        const float* y = data() + a.y;
        const auto* w = model.file.data + a.w;
        auto weight = [&](size_t i) {
            if (!model.c.quantized()) return bf16(w, i);
            size_t rows = op == Op::Embed ? a.aux : count;
            if (a.w == model.output_head && a.w != model.embedding)
                return group64_weight(w, i, rows * a.n, 4);
            if (model.c.int4())
                return group64_weight(w, i, rows * a.n, model.c.group64_bits(a.w == model.embedding));
            if (model.c.planar_q8()) {
                const auto* scales = a.scale_offset ? model.file.data + a.scale_offset : w + rows * a.n;
                return fp32(scales, i / 32) * std::bit_cast<int8_t>(w[i]);
            }
            const auto* block = w + 36 * (i / 32);
            float scale;
            std::memcpy(&scale, block, 4);
            return scale * std::bit_cast<int8_t>(block[4 + i % 32]);
        };
        switch (op) {
        case Op::Embed:
            for (U i = 0; i < count; ++i) out[i] = weight(size_t(a.p) * a.n + i);
            break;
        case Op::Matvec:
            for (U row = 0; row < count; ++row) {
                float sum = 0;
                for (U i = 0; i < a.n; ++i) sum += x[i] * weight(size_t(row) * a.n + i);
                out[row] = sum;
            }
            break;
        case Op::Matmul:
            for (U row = 0; row < count; ++row) {
                std::array<float, max_prefill_chunk> sums{};
                for (U i = 0; i < a.n; ++i) {
                    float value = weight(size_t(row) * a.n + i);
                    for (U t = 0; t < a.p; ++t) sums[t] += x[t * a.n + i] * value;
                }
                for (U t = 0; t < a.p; ++t) out[t * count + row] = sums[t];
            }
            break;
        case Op::Norm:
            for (U row = 0; row < count; ++row) {
                const float* head = x + row * a.n;
                float sum = 0;
                for (U i = 0; i < a.n; ++i) sum += head[i] * head[i];
                float scale = 1.0f / std::sqrt(sum / a.n + a.eps);
                for (U i = 0; i < a.n; ++i) {
                    U j = row * a.n + i;
                    float adjusted = fp32(w, i) + float(a.p);
                    float normalized = (head[i] * scale) * adjusted;
                    out[j] = a.groups ? normalized * silu(y[j]) : normalized;
                }
            }
            break;
        case Op::Rope:
            for (U i = 0; i < count; ++i) {
                U half = a.n / 2, j = i % half, k = (i / half) * a.stride + j;
                U position = a.p ? (i / (a.p * half)) * half + j : j;
                float left = out[k], right = out[k + half];
                out[k] = left * x[position] - right * y[position];
                out[k + half] = right * x[position] + left * y[position];
            }
            break;
        case Op::Copy:
            if (a.stride) {
                for (U i = 0; i < count; ++i) out[i] = x[(i / a.n) * a.stride + (i % a.n)];
            } else {
                std::copy_n(x, count, out);
            }
            break;
        case Op::Scores:
            for (U i = 0; i < count; ++i) {
                U head = i / a.p, pos = i % a.p;
                const float* q = x + head * a.n;
                const float* k = y + pos * a.stride + (head / a.groups) * a.n;
                float sum = 0;
                for (U j = 0; j < a.n; ++j) sum += q[j] * k[j];
                out[i] = sum / std::sqrt(float(a.n));
            }
            break;
        case Op::Softmax:
            for (U head = 0; head < count; ++head) {
                float* scores = out + head * a.n;
                float max = *std::max_element(scores, scores + a.n), sum = 0;
                for (U i = 0; i < a.n; ++i) {
                    scores[i] = std::exp(scores[i] - max);
                    sum += scores[i];
                }
                for (U i = 0; i < a.n; ++i) scores[i] /= sum;
            }
            break;
        case Op::Context:
            for (U i = 0; i < count; ++i) {
                U head = i / a.n, channel = i % a.n;
                float sum = 0;
                for (U pos = 0; pos < a.p; ++pos)
                    sum += x[head * a.p + pos] * y[pos * a.stride + (head / a.groups) * a.n + channel];
                out[i] = sum;
            }
            break;
        case Op::Add:
            for (U i = 0; i < count; ++i) out[i] += x[i];
            break;
        case Op::SwiGLU:
            for (U i = 0; i < count; ++i) out[i] = (out[i] / (1.0f + std::exp(-out[i]))) * x[i];
            break;
        case Op::SigmoidGate:
            for (U i = 0; i < count; ++i) out[i] /= 1.0f + std::exp(-x[i]);
            break;
        case Op::Conv:
            for (U i = 0; i < count; ++i) {
                float* history = data() + a.y + i * a.n;
                for (U t = 0; t < std::max(1u, a.tokens); ++t) {
                    float& slot = out[t * count + i];
                    for (U j = 1; j < a.n; ++j) history[j - 1] = history[j];
                    history[a.n - 1] = slot;
                    float sum = 0;
                    for (U j = 0; j < a.n; ++j) sum += history[j] * fp32(w, i * a.n + j);
                    slot = silu(sum);
                }
            }
            break;
        case Op::L2:
            for (U row = 0; row < count; ++row) {
                float* head = out + (row / a.p) * a.stride + (row % a.p) * a.n;
                float sum = 0;
                for (U j = 0; j < a.n; ++j) sum += head[j] * head[j];
                float scale = 1.0f / std::sqrt(sum + a.eps);
                for (U j = 0; j < a.n; ++j) head[j] *= scale;
            }
            break;
        case Op::Decay:
            for (U i = 0; i < count; ++i) {
                U head = i % a.p, offset = 2 * (i / a.p) * a.p + head;
                float z = x[i] + fp32(w, head);
                float softplus = z > 20 ? z : std::log1p(std::exp(z));
                out[offset] = std::exp(-std::exp(fp32(model.file.data + a.aux, head)) * softplus);
                out[offset + a.p] = 1.0f / (1.0f + std::exp(-y[i]));
            }
            break;
        case Op::Delta:
            for (U i = 0; i < count; ++i) {
                U head = i / a.p;
                const float* q = x + (head / a.groups) * a.n;
                const float* k = q + a.stride;
                // State is [value head, key channel, value channel].
                float* state = data() + a.aux + head * a.n * a.p + i % a.p;
                float estimate = 0;
                for (U j = 0; j < a.n; ++j) {
                    state[j * a.p] *= y[head];
                    estimate += state[j * a.p] * k[j];
                }
                float correction = (x[2 * a.stride + i] - estimate) * y[head + count / a.p];
                float scale = 1.0f / std::sqrt(float(a.n));
                float result = 0;
                for (U j = 0; j < a.n; ++j) {
                    state[j * a.p] += k[j] * correction;
                    result += state[j * a.p] * (q[j] * scale);
                }
                out[i] = result;
            }
            break;
        case Op::DeltaBlock:
            // Match the single-token arithmetic in the CPU reference.
            for (U t = 0; t < a.tokens; ++t) {
                Args step = a;
                step.out += t * count;
                step.x += t * (2 * a.stride + count);
                step.y += t * 2 * (count / a.p);
                run_op(Op::Delta, step, count);
            }
            break;
        case Op::Bf16SimdMatvec:
        case Op::ArgmaxFinish:
        case Op::ArgmaxTiles:
        case Op::TopKTiles:
        case Op::TopKFinish:
        case Op::ResidualNorm:
        case Op::AttentionPrep:
        case Op::AttentionStep:
        case Op::AttentionSplit:
        case Op::AttentionMerge:
        case Op::ConvNorm:
        case Op::DeltaGates:
        case Op::PlanarSimdMatvec:
        case Op::SplitMatvec:
        case Op::FusedMlp:
        case Op::Count:
            throw std::logic_error("invalid operation");
        }
    }
};

#ifdef QWEN_METAL
#include "metal_backend.hpp"
#endif

struct State {
    U x, norm, q, k, v, att, delta, gate, up, cos, sin, scores, keys, values, logits, size;
    U packed_q, attention_gate, mixed, z, beta, decay, delta_gate, history, recurrent;
    U batch_tokens = 0, argmax_tiles = 0;
    U attention_partials = 0, partial_queries = 1;
    U gpu_top_k;
    bool block_gdn, single_gdn;
    std::vector<float> inv_freq;

    State(const Config& c, U context, U chunk, bool dump, bool block_gdn, bool single_gdn, U decode_batch = 1,
          U gpu_top_k = 0, U decode_rope_slots = 0, bool flash_decode = false)
        : gpu_top_k(gpu_top_k), block_gdn(block_gdn), single_gdn(single_gdn), inv_freq(c.rotary / 2) {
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

    void prepare_rope(float* scratch, U pos, U count) const {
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
    void forward(Backend& b, const Model& model, std::span<const U> tokens,
                 U pos, U context, bool output, bool dump = false, U sample_out = 0, U seed = 0,
                 bool decoding = false) const {
        prepare_rope(b.data(), pos, static_cast<U>(tokens.size()));
        b.begin();
        encode(b, model, tokens, pos, context, output, dump, 0, 0, decoding);
        if (sample_out) sample(b, model.c, sample_out, pos + static_cast<U>(tokens.size()) - 1, seed);
        b.end();
    }

    template<class Backend>
    void sample(Backend& b, const Config& c, U out, U pos, U seed) const {
        U tiles = (c.vocab + 1023) / 1024;
        if (gpu_top_k <= 1) {
            b.run(Op::ArgmaxTiles, {.out=argmax_tiles, .x=logits, .n=c.vocab}, tiles);
            b.run(Op::ArgmaxFinish, {.out=out, .x=logits, .y=argmax_tiles, .n=tiles}, 1);
        } else {
            b.run(Op::TopKTiles, {.out=argmax_tiles, .x=logits, .n=c.vocab, .groups=gpu_top_k}, tiles);
            b.run(Op::TopKFinish, {.out=out, .x=logits, .y=argmax_tiles, .w=seed,
                                  .n=tiles * gpu_top_k, .p=pos, .groups=gpu_top_k}, 1);
        }
    }

    template<class Backend>
    void encode(Backend& b, const Model& model, std::span<const U> tokens,
                U pos, U context, bool output, bool dump, U gpu_token = 0, U rope_slot = 0,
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
                U key = keys + full_index * context * c.kvdim();
                U value = values + full_index * context * c.kvdim();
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

    template<class Backend>
    void decode(Backend& b, const Model& model, U token, U pos, U count, U context, U seed) const {
        prepare_rope(b.data(), pos, count);
        b.data()[batch_tokens] = std::bit_cast<float>(token);
        b.begin();
        for (U i = 0; i < count; ++i) {
            encode(b, model, std::span<const U>(&token, 1), pos + i, context, true, false, batch_tokens + i, i, true);
            sample(b, model.c, batch_tokens + i + 1, pos + i, seed);
        }
        b.end();
    }
};

struct Options {
    std::string_view backend = "cpu";
    U generate = 0;
    U eos = 248046;
    const char* logits = nullptr;
    bool benchmark = false;
    std::string_view profile_decode;
    bool profile_prefill = false;
    bool block_gdn = false;
    bool single_gdn = false;
    bool q8_gemv_packed = false;
    bool q8_fused_mlp = false;
    bool q8_lm_head_split = false;
    bool q8_fast = false;
    bool fuse_decode = false;
    bool flash_decode = false;
    bool decode_async = false;
    U prefill_chunk = 1;
    U decode_batch = 1;
    U gpu_top_k = 0, seed = 0;
    bool bf16_gemv = false, runtime_stats = false;
    std::string_view gemv_bench;
    U gemv_repeat = 30;
    std::vector<U> prompt;
};

static U number(std::string_view arg) {
    U result;
    auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), result);
    if (ec != std::errc{} || end != arg.data() + arg.size())
        throw std::runtime_error("invalid integer: " + std::string(arg));
    return result;
}

// A single prompt lineage owns the worker's KV arena. KV rows below a
// checkpoint are immutable. Only the destructive GDN/conv state needs a copy.
struct PrefixCache {
    struct Snapshot { U pos; std::vector<float> state; };
    U slots, anchor = 0, tail = 0, stride = 0, hits = 0;
    std::vector<U> prompt;
    std::vector<Snapshot> saved;

    U restore(const Options& o, float* history) {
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
        if (hits) std::copy(saved.back().state.begin(), saved.back().state.end(), history);
        return hits;
    }

    void save(U pos, const State& s, const float* arena) {
        if (!slots || pos > tail || (pos != anchor && pos != tail && pos % stride)) return;
        if (saved.size() == slots) {
            auto victim = saved.begin();
            if (slots > 1 && victim->pos == anchor) ++victim;
            saved.erase(victim);
        }
        saved.push_back({pos, std::vector<float>(arena + s.history, arena + s.size)});
    }
};

template<class Backend, class Emit, class Cancel>
bool infer(Backend& b, const Model& model, const State& s, const Options& o, U context,
           Emit emit_token, Cancel cancelled, bool report_timing, PrefixCache* cache = nullptr) {
    std::ofstream dump;
    if (o.logits) {
        dump.open(o.logits, std::ios::binary);
        if (!dump) throw std::runtime_error("cannot open logits output");
    }
    auto reset = [&] { std::fill(b.data() + s.history, b.data() + s.size, 0.0f); };
    U restored = cache ? cache->restore(o, b.data() + s.history) : 0;
    if (!restored) reset();
    std::vector<double> token_ms;
    DecodeProfile prefill_profile{.per_op=false, .budget=true, .mode="budget-kernels"};
    DecodeProfile profile{.per_op=o.profile_decode == "ops", .budget=is_budget_profile(o.profile_decode),
                          .mode=o.profile_decode};
    if (o.benchmark) {
        size_t warmup = std::min<size_t>(o.prefill_chunk, o.prompt.size());
        s.forward(b, model, std::span(o.prompt).first(warmup), 0, context, true);
        reset();
        token_ms.reserve(o.generate);
    }
    RuntimeStats prefill_stats, decode_stats;
    double prefill_to_logits_ms = 0;
    auto start = std::chrono::steady_clock::now();
    U token = o.prompt.front();
    U steps = U(o.prompt.size()) + o.generate - (o.generate > 0 && !o.logits ? 1 : 0);
    bool stopped = false;
    auto emit = [&](double ready_ms) {
        if (o.benchmark) token_ms.push_back(ready_ms);
        emit_token(token);
        stopped = !o.benchmark && (token == o.eos || (model.c.vocab == 248320 && token == 248044));
        return stopped;
    };
    for (U pos = restored; pos < steps && !stopped && !cancelled();) {
        if (o.runtime_stats) b.stats = pos < o.prompt.size() ? &prefill_stats : &decode_stats;
        if constexpr (requires { b.finish_encoding(); }) {
            if (o.decode_async && pos >= o.prompt.size()) {
                // Prepare read-only RoPE data before either command buffer can access scratch.
                s.prepare_rope(b.data(), pos, steps - pos);
                auto record = [&](U step) {
                    U relative = step - static_cast<U>(o.prompt.size());
                    U input = s.batch_tokens + relative % 2;
                    U output = s.batch_tokens + (relative + 1) % 2;
                    b.begin();
                    s.encode(b, model, std::span<const U>(&token, 1), step, context, true, false, input, relative, true);
                    s.sample(b, model.c, output, step, o.seed);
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
            s.decode(b, model, token, pos, count, context, o.seed);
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
        s.forward(b, model, tokens, pos, context, last_prompt || o.logits, o.logits != nullptr,
                  sample_out, o.seed, pos >= o.prompt.size());
        if (cache && !last_prompt) cache->save(next, s, b.data());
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
            dump.write(reinterpret_cast<const char*>(logits), tokens.size() * model.c.vocab * sizeof(float));
            if (!dump) throw std::runtime_error("cannot write logits");
            logits += (tokens.size() - 1) * model.c.vocab;
        }
        if (last_prompt && pos < context) {
            auto argmax_start = b.profile ? Clock::now() : Clock::time_point{};
            token = sample_out ? std::bit_cast<U>(b.data()[sample_out])
                               : static_cast<U>(std::max_element(logits, logits + model.c.vocab) - logits);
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

template<class Backend>
void infer(Backend& b, const Model& model, const State& s, const Options& o, U context) {
    infer(b, model, s, o, context, [](U token) { std::cout << token << '\n'; }, [] { return false; }, true);
}

#ifdef QWEN_METAL
static void benchmark_gemv(const Model& model, const Options& options) {
    const auto& c = model.c;
    U rows, cols, offset;
    if (options.gemv_bench == "head") {
        rows = c.vocab; cols = c.dim; offset = model.output_head;
    } else if (options.gemv_bench == "gate") {
        rows = c.ff; cols = c.dim; offset = model.layers.front().gate;
    } else if (options.gemv_bench == "down") {
        rows = c.dim; cols = c.ff; offset = model.layers.front().down;
    } else {
        throw std::runtime_error("GEMV target must be head, gate or down");
    }
    Metal backend(model, rows + cols, false, options.q8_gemv_packed, false,
                  options.q8_lm_head_split, options.q8_fast, false, options.bf16_gemv);
    for (U i = 0; i < cols; ++i) backend.data()[i] = std::sin(float(i + 1) * 0.125f);
    auto run = [&] {
        backend.begin();
        if (options.gemv_bench == "head" && options.q8_lm_head_split)
            backend.run(Op::SplitMatvec, {.out=cols, .w=offset, .n=cols}, rows);
        else
            backend.run(Op::Matvec, {.out=cols, .w=offset, .n=cols}, rows);
        backend.end();
    };
    for (U i = 0; i < 3; ++i) run();
    RuntimeStats stats;
    backend.stats = &stats;
    for (U i = 0; i < options.gemv_repeat; ++i) run();
    if (stats.gpu_timed_buffers != stats.command_buffers || stats.gpu_ms <= 0)
        throw std::runtime_error("GEMV benchmark requires valid Metal GPU timestamps");
    uint64_t elements = uint64_t(rows) * cols;
    uint64_t bytes = options.gemv_bench == "head" && model.output_head != model.embedding
        ? elements / 64 * 36 : c.matrix_bytes(elements, options.gemv_bench == "head");
    double ms = stats.gpu_ms / options.gemv_repeat;
    double checksum = 0;
    for (U i = 0; i < rows; ++i) checksum += backend.data()[cols + i];
    if (!std::isfinite(checksum)) throw std::runtime_error("GEMV output is non-finite");
    std::cout << "{\"tensor\":\"" << options.gemv_bench << "\",\"rows\":" << rows << ",\"cols\":" << cols
              << ",\"weight_bytes\":" << bytes << ",\"repeats\":" << options.gemv_repeat
              << ",\"gpu_ms_mean\":" << ms << ",\"effective_weight_gb_s\":" << bytes / (ms * 1e6)
              << ",\"checksum\":" << checksum << ",\"runtime_stats\":";
    stats.print(std::cout);
    std::cout << "}\n";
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

static void run_worker(const Model& model, U capacity, U slots, bool metrics) {
    if (slots > 8) throw std::runtime_error("prefix cache supports at most 8 snapshots");
    PrefixCache cache{.slots=slots};
    if (capacity < 2 || capacity > model.c.context)
        throw std::runtime_error("worker capacity exceeds the model context or is less than two tokens");
    Options options;
    options.backend = "metal";
    options.gpu_top_k = 1;
    if (model.c.weight_format != WeightFormat::Q8) options.prefill_chunk = max_prefill_chunk;
    options.block_gdn = options.prefill_chunk > 1 && model.c.linear_kd == 128;
    bool planar = model.c.planar_q8();
    options.decode_async = planar;
    // The worker reuses one arena. Reserve distinct RoPE positions for any legal request.
    State state(model.c, capacity, options.prefill_chunk, false, options.block_gdn, false, 1, 1,
                options.decode_async ? capacity : 0, planar);
    Metal backend(model, state.size, false, false, false, false, planar, true, false, false, planar, planar);

    options.prompt = {0};
    options.generate = 1;
    infer(backend, model, state, options, capacity, [](U) {}, [] { return false; }, false);
    std::cout << "ready" << std::endl;

    // One request line contains max_tokens, EOS, then prompt IDs. The caller can send
    // a separate cancel line and must consume the terminal line before submitting more work.
    WorkerInput input;
    std::string line;
    while (input.line(line)) {
        if (line == "cancel") continue;  // Cancellation can race with natural completion.
        std::istringstream request(line);
        if (!(request >> options.generate >> options.eos) || options.generate == 0 || options.eos >= model.c.vocab)
            throw std::runtime_error("invalid worker generation parameters");
        options.prompt.clear();
        std::string field;
        while (request >> field) {
            U token = number(field);
            if (token >= model.c.vocab) throw std::runtime_error("worker token exceeds vocabulary");
            options.prompt.push_back(token);
        }
        size_t context = options.prompt.size() + size_t(options.generate);
        if (options.prompt.empty() || context > capacity)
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
        // Keep the per-layer KV stride fixed across different request lengths.
        bool stopped = infer(backend, model, state, options, capacity, output, check_cancel, false, &cache);
        std::cout << (cancelled ? "cancelled" : stopped ? "stop" : "length") << std::endl;
    }
}
#endif

int main(int argc, char** argv) try {
    if ((argc == 4 || (argc == 6 && std::string_view(argv[4]) == "--prefix-cache-slots")) &&
        std::string_view(argv[2]) == "--worker-context") {
#ifdef QWEN_METAL
        run_worker(Model(argv[1]), number(argv[3]), argc == 6 ? number(argv[5]) : 0, argc == 6);
        return 0;
#else
        throw std::runtime_error("worker requires Metal");
#endif
    }
    if (argc < 3) {
        std::cerr << "usage: qwen MODEL [--backend cpu|metal|metal-step] [--generate N] "
                     "[--eos ID] [--logits FILE] [--benchmark] [--prefill-chunk N] [--gdn-block] [--gdn-single] "
                     "[--gemv-bench head|gate|down] [--gemv-repeat N] "
                     "[--q8-gemv-packed] [--q8-fused-mlp] [--q8-lm-head-split] [--q8-fast] [--bf16-gemv] [--decode-batch N] [--runtime-stats] "
                     "[--fuse-decode] [--flash-decode] [--decode-async] [--gpu-top-k N] [--seed N] "
                     "[--profile-prefill] [--profile-decode stages|ops|budget|budget-detail|budget-kernels] TOKEN...\n";
        return 2;
    }
    Options options;
    for (int i = 2; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (!arg.starts_with("--")) {
            options.prompt.push_back(number(arg));
            continue;
        }
        if (arg == "--benchmark") {
            options.benchmark = true;
            continue;
        }
        if (arg == "--gdn-block") {
            options.block_gdn = true;
            continue;
        }
        if (arg == "--gdn-single") {
            options.single_gdn = true;
            continue;
        }
        if (arg == "--q8-gemv-packed") {
            options.q8_gemv_packed = true;
            continue;
        }
        if (arg == "--q8-fused-mlp") {
            options.q8_fused_mlp = true;
            continue;
        }
        if (arg == "--q8-lm-head-split") {
            options.q8_lm_head_split = true;
            continue;
        }
        if (arg == "--bf16-gemv") {
            options.bf16_gemv = true;
            continue;
        }
        if (arg == "--profile-prefill") {
            options.profile_prefill = true;
            continue;
        }
        if (arg == "--runtime-stats") {
            options.runtime_stats = true;
            continue;
        }
        if (arg == "--q8-fast") {
            options.q8_fast = true;
            continue;
        }
        if (arg == "--fuse-decode") {
            options.fuse_decode = true;
            continue;
        }
        if (arg == "--flash-decode") {
            options.flash_decode = true;
            continue;
        }
        if (arg == "--decode-async") {
            options.decode_async = true;
            continue;
        }
        if (++i >= argc) throw std::runtime_error("missing value for " + std::string(arg));
        if (arg == "--backend") options.backend = argv[i];
        else if (arg == "--gemv-bench") options.gemv_bench = argv[i];
        else if (arg == "--gemv-repeat") options.gemv_repeat = number(argv[i]);
        else if (arg == "--generate") options.generate = number(argv[i]);
        else if (arg == "--decode-batch") options.decode_batch = number(argv[i]);
        else if (arg == "--gpu-top-k") options.gpu_top_k = number(argv[i]);
        else if (arg == "--seed") options.seed = number(argv[i]);
        else if (arg == "--prefill-chunk") options.prefill_chunk = number(argv[i]);
        else if (arg == "--profile-decode") options.profile_decode = argv[i];
        else if (arg == "--eos") options.eos = number(argv[i]);
        else if (arg == "--logits") options.logits = argv[i];
        else throw std::runtime_error("unknown option: " + std::string(arg));
    }

    std::error_code path_error;
    if (options.logits && std::filesystem::equivalent(argv[1], options.logits, path_error))
        throw std::runtime_error("model and logits paths must differ");
    Model model(argv[1]);
    if (options.gemv_bench.empty() && options.prompt.empty())
        throw std::runtime_error("at least one token is required");
    if (options.bf16_gemv && (model.c.quantized() ||
        (options.backend != "metal" && options.backend != "metal-step")))
        throw std::runtime_error("--bf16-gemv requires BF16 weights and a Metal backend");
    if (options.profile_prefill && (!options.benchmark || options.backend != "metal"))
        throw std::runtime_error("--profile-prefill requires --benchmark --backend metal");
    if (options.runtime_stats && (!options.benchmark ||
        (options.backend != "metal" && options.backend != "metal-step")))
        throw std::runtime_error("--runtime-stats requires a Metal backend and --benchmark");
    if (!options.profile_decode.empty() && options.profile_decode != "stages" &&
        options.profile_decode != "ops" && !is_budget_profile(options.profile_decode))
        throw std::runtime_error("unknown decode profiling mode");
    if (!options.profile_decode.empty() && (!options.benchmark || options.backend == "metal-step"))
        throw std::runtime_error("decode profiling requires --benchmark and the cpu or metal backend");
    if (is_budget_profile(options.profile_decode) &&
        (options.backend != "metal" || !model.c.quantized() || model.c.int4() || options.q8_fused_mlp))
        throw std::runtime_error("decode budget requires Metal and Q8 weights with separate MLP projections");
    if (!options.decode_batch || options.decode_batch > 8)
        throw std::runtime_error("decode batch must be between 1 and 8");
    if (options.gpu_top_k && (options.gpu_top_k > std::min(32u, model.c.vocab) ||
        options.backend != "metal" || !options.generate || options.logits || !options.profile_decode.empty()))
        throw std::runtime_error("--gpu-top-k requires Metal generation without logits dump or profiling, with K between 1 and min(32, vocabulary size)");
    if (options.decode_async && (!options.gpu_top_k || options.decode_batch != 1))
        throw std::runtime_error("--decode-async requires --gpu-top-k with single-token decode");
    if (options.decode_batch > 1 &&
        (options.backend != "metal" || !options.generate || options.logits || !options.profile_decode.empty()))
        throw std::runtime_error("batched decode requires Metal generation without logits dump or profiling");
    if (options.benchmark && (options.generate < 2 || options.logits))
        throw std::runtime_error("--benchmark requires at least two generated tokens and no logits dump");
    if (options.prompt.size() + size_t(options.generate) > model.c.context)
        throw std::runtime_error("prompt and generation exceed context limit");
    for (U token : options.prompt)
        if (token >= model.c.vocab) throw std::runtime_error("token exceeds vocabulary");
    U context = static_cast<U>(options.prompt.size() + options.generate);
    if (!options.prefill_chunk || options.prefill_chunk > max_prefill_chunk)
        throw std::runtime_error("prefill chunk must be between 1 and 32");
    if (options.prefill_chunk > 1 && model.c.weight_format == WeightFormat::Q8)
        throw std::runtime_error("chunked Q8 prefill requires planar Q8 weights");
    if (options.q8_gemv_packed &&
        (model.c.weight_format != WeightFormat::Q8 || (options.backend != "metal" && options.backend != "metal-step")))
        throw std::runtime_error("--q8-gemv-packed requires interleaved Q8 weights and a Metal backend");
    if (options.q8_fused_mlp &&
        (model.c.weight_format != WeightFormat::Q8 || (options.backend != "metal" && options.backend != "metal-step")))
        throw std::runtime_error("--q8-fused-mlp requires interleaved Q8 weights and a Metal backend");
    if (options.q8_lm_head_split &&
        (model.c.weight_format != WeightFormat::Q8 || (options.backend != "metal" && options.backend != "metal-step")))
        throw std::runtime_error("--q8-lm-head-split requires interleaved Q8 weights and a Metal backend");
    if (options.q8_fast && (!model.c.quantized() || model.c.int4() ||
        (options.backend != "metal" && options.backend != "metal-step")))
        throw std::runtime_error("--q8-fast requires Q8 weights and a Metal backend");
    if (options.fuse_decode && (!model.c.planar_q8() ||
        (options.backend != "metal" && options.backend != "metal-step")))
        throw std::runtime_error("--fuse-decode requires planar Q8 weights and a Metal backend");
    if (options.flash_decode && !options.fuse_decode)
        throw std::runtime_error("--flash-decode requires --fuse-decode");
    U chunk = std::min<U>(options.prefill_chunk, static_cast<U>(options.prompt.size()));
    if (options.block_gdn && options.prefill_chunk == 1)
        throw std::runtime_error("--gdn-block requires --prefill-chunk greater than 1");
    if (options.single_gdn && options.backend != "metal" && options.backend != "metal-step")
        throw std::runtime_error("--gdn-single requires a Metal backend");
    if ((options.block_gdn || options.single_gdn) && options.backend != "cpu" && model.c.linear_kd != 128)
        throw std::runtime_error("Metal Gated DeltaNet block kernel requires 128 key channels");
    if (!options.gemv_bench.empty()) {
        if (options.backend != "metal" || options.generate || options.logits || options.benchmark ||
            !options.profile_decode.empty() || !options.prompt.empty() || options.q8_fused_mlp)
            throw std::runtime_error("--gemv-bench requires Metal and standalone GEMV options");
        if (!options.gemv_repeat || options.gemv_repeat > 10000)
            throw std::runtime_error("--gemv-repeat must be between 1 and 10000");
#ifdef QWEN_METAL
        benchmark_gemv(model, options);
        return 0;
#else
        throw std::runtime_error("Metal backend unavailable");
#endif
    }
    State state(model.c, context, chunk, options.logits != nullptr, options.block_gdn,
                options.single_gdn, options.decode_batch, options.gpu_top_k,
                options.decode_async ? options.generate : 0, options.flash_decode);
    if (options.backend == "cpu") {
        Cpu backend(model, state.size);
        infer(backend, model, state, options, context);
#ifdef QWEN_METAL
    } else if (options.backend == "metal" || options.backend == "metal-step") {
        bool argmax = options.gpu_top_k == 1 || (options.gpu_top_k == 0 && options.decode_batch > 1);
        Metal backend(model, state.size, options.backend == "metal-step",
                      options.q8_gemv_packed, options.q8_fused_mlp, options.q8_lm_head_split, options.q8_fast,
                      argmax, options.bf16_gemv, options.gpu_top_k > 1, options.fuse_decode, options.flash_decode);
        if (options.profile_prefill || is_budget_profile(options.profile_decode)) backend.init_budget();
        infer(backend, model, state, options, context);
#endif
    } else {
        throw std::runtime_error("backend unavailable: " + std::string(options.backend));
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
