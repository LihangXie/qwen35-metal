#pragma once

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

// Backends see only storage and quantization, never the layer graph.
struct WeightView {
    const Mapping& file;
    U embedding, output_head;
    bool quantized, planar_q8, int4;
    U tied_bits;
};

enum class Op { Embed, Matvec, Norm, Rope, Copy, Scores, Softmax, Context, Add, SwiGLU, SigmoidGate, Conv, L2, Decay, Delta, Matmul, DeltaBlock, FusedMlp, SplitMatvec, PlanarSimdMatvec, ArgmaxTiles, ArgmaxFinish, Bf16SimdMatvec, TopKTiles, TopKFinish,
                ResidualNorm, AttentionPrep, AttentionStep, ConvNorm, DeltaGates, AttentionSplit, AttentionMerge, Count };

inline bool is_budget_profile(std::string_view mode) {
    return mode == "budget" || mode == "budget-detail" || mode == "budget-kernels";
}
using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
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
