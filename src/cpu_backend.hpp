#pragma once
#include "core.hpp"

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
    WeightView model;
    std::vector<float> scratch;
    DecodeProfile* profile = nullptr;
    bool lm_head = false;
    Cpu(WeightView model, U size) : model(model), scratch(size) {}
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
            if (!model.quantized) return bf16(w, i);
            size_t rows = op == Op::Embed ? a.aux : count;
            if (a.w == model.output_head && a.w != model.embedding)
                return group64_weight(w, i, rows * a.n, 4);
            if (model.int4)
                return group64_weight(w, i, rows * a.n, a.w == model.embedding ? model.tied_bits : 4);
            if (model.planar_q8) {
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
