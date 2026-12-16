#include "cpu_backend.hpp"
#include "models/qwen35.hpp"
#include "worker.hpp"
#ifdef QWEN_METAL
#include "metal_backend.hpp"
#endif

using qwen35::Model;
using qwen35::State;

struct Options : GenerationOptions {
    bool block_gdn = false;
    bool single_gdn = false;
    bool q8_gemv_packed = false;
    bool q8_fused_mlp = false;
    bool q8_lm_head_split = false;
    bool q8_fast = false;
    bool fuse_decode = false;
    bool flash_decode = false;
    bool bf16_gemv = false;
    std::string_view gemv_bench;
    U gemv_repeat = 30;
};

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
    Metal backend(model.weights(), rows + cols, false, options.q8_gemv_packed, false,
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

static void run_worker(const Model& model, U capacity, U slots, bool metrics) {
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
    State state(model, capacity, options.prefill_chunk, false, options.block_gdn, false, 1, 1,
                options.decode_async ? capacity : 0, planar);
    Metal backend(model.weights(), state.size, false, false, false, false, planar, true, false, false, planar, planar);

    worker_loop(backend, state, options, slots, metrics);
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
    options.eos = qwen35::default_eos;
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
    State state(model, context, chunk, options.logits != nullptr, options.block_gdn,
                options.single_gdn, options.decode_batch, options.gpu_top_k,
                options.decode_async ? options.generate : 0, options.flash_decode);
    if (options.backend == "cpu") {
        Cpu backend(model.weights(), state.size);
        infer(backend, state, options);
#ifdef QWEN_METAL
    } else if (options.backend == "metal" || options.backend == "metal-step") {
        bool argmax = options.gpu_top_k == 1 || (options.gpu_top_k == 0 && options.decode_batch > 1);
        Metal backend(model.weights(), state.size, options.backend == "metal-step",
                      options.q8_gemv_packed, options.q8_fused_mlp, options.q8_lm_head_split, options.q8_fast,
                      argmax, options.bf16_gemv, options.gpu_top_k > 1, options.fuse_decode, options.flash_decode);
        if (options.profile_prefill || is_budget_profile(options.profile_decode)) backend.init_budget();
        infer(backend, state, options);
#endif
    } else {
        throw std::runtime_error("backend unavailable: " + std::string(options.backend));
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
