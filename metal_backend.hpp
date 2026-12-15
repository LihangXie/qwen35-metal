#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <array>

#include "build/metal_source.hpp"

struct Metal {
    NS::SharedPtr<NS::AutoreleasePool> pool;
    NS::SharedPtr<MTL::Device> device;
    NS::SharedPtr<MTL::CommandQueue> queue;
    NS::SharedPtr<MTL::Buffer> weights, scratch;
    std::array<NS::SharedPtr<MTL::ComputePipelineState>, size_t(Op::Count)> pipes;
    NS::SharedPtr<NS::AutoreleasePool> token_pool;
    MTL::CommandBuffer* command = nullptr;
    MTL::ComputeCommandEncoder* encoder = nullptr;
    bool step;
    bool q8_gemv_packed;
    bool q8_fused_mlp;
    bool q8_lm_head_split;
    bool q8_fast;
    bool fuse_decode;
    bool planar_q8;
    bool bf16_gemv;
    bool int4;
    U tied_weight, tied_bits;
    U output_head;
    NS::SharedPtr<MTL::ComputePipelineState> int4_head_pipe, chunk32_pipe, chunk8_pipe, tile8_pipe;
    RuntimeStats* stats = nullptr;
    Clock::time_point encoding_start{};
    DecodeProfile* profile = nullptr;
    bool lm_head = false;
    enum class Pass { Other, BodyGemv, Head, Gdn, Attention, Misc };
    static constexpr size_t max_timed_passes = 2048;
    NS::SharedPtr<MTL::CounterSampleBuffer> timestamps;
    std::array<Pass, max_timed_passes> timed_passes{};
    std::array<Op, max_timed_passes> timed_ops{};
    size_t timed_pass_count = 0;
    Pass current_pass = Pass::Other;
    MTL::Timestamp cpu_before = 0, gpu_before = 0, cpu_after = 0, gpu_after = 0;

    Metal(const Model& model, U size, bool step, bool q8_gemv_packed, bool q8_fused_mlp,
          bool q8_lm_head_split, bool q8_fast, bool argmax, bool bf16_gemv,
          bool topk = false, bool fuse_decode = false, bool flash_decode = false)
        : pool(NS::TransferPtr(NS::AutoreleasePool::alloc()->init())),
          device(NS::TransferPtr(MTL::CreateSystemDefaultDevice())), step(step),
          q8_gemv_packed(q8_gemv_packed), q8_fused_mlp(q8_fused_mlp), q8_lm_head_split(q8_lm_head_split),
          q8_fast(q8_fast), fuse_decode(fuse_decode), planar_q8(model.c.planar_q8()), bf16_gemv(bf16_gemv), int4(model.c.int4()),
          tied_weight(model.embedding), tied_bits(int4 ? model.c.group64_bits(true) : 0),
          output_head(model.output_head) {
        if (!device) throw std::runtime_error("no Metal device available in this process");
        if (!device->hasUnifiedMemory())
            throw std::runtime_error("Metal with unified memory is required");
        if (model.file.mapped > device->maxBufferLength() ||
            size_t(size) * sizeof(float) > device->maxBufferLength())
            throw std::runtime_error("model or KV cache exceeds the Metal buffer limit");

        queue = NS::TransferPtr(device->newCommandQueue());
        weights = NS::TransferPtr(device->newBuffer(model.file.data, model.file.mapped,
                                                    MTL::ResourceStorageModeShared, nullptr));
        scratch = NS::TransferPtr(device->newBuffer(size_t(size) * sizeof(float),
                                                    MTL::ResourceStorageModeShared));
        if (!queue || !weights || !scratch)
            throw std::runtime_error("Metal queue or shared buffer allocation failed");
        if (weights->contents() != model.file.data)
            throw std::runtime_error("Metal weight buffer is not backed by the mapping");

        auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        options->setFastMathEnabled(false);
        NS::Error* error = nullptr;
        auto library = NS::TransferPtr(device->newLibrary(string(metal_source), options.get(), &error));
        if (!library) fail("Metal shader compilation failed", error);
        if (planar_q8) {
            auto function = NS::TransferPtr(library->newFunction(string("matmul_q8_chunk32")));
            if (!function) throw std::runtime_error("missing Q8 chunk32 shader");
            chunk32_pipe = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
            if (!chunk32_pipe) fail("Q8 chunk32 pipeline", error);
            if (chunk32_pipe->threadExecutionWidth() != 32)
                throw std::runtime_error("Q8 chunk32 requires 32-lane SIMD groups");
            function = NS::TransferPtr(library->newFunction(string("matmul_q8_chunk8")));
            if (!function) throw std::runtime_error("missing Q8 chunk8 shader");
            chunk8_pipe = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
            if (!chunk8_pipe) fail("Q8 chunk8 pipeline", error);
            if (chunk8_pipe->threadExecutionWidth() != 32)
                throw std::runtime_error("Q8 chunk8 requires 32-lane SIMD groups");
        }
        if (flash_decode) {
            auto function = NS::TransferPtr(library->newFunction(string("attention_tile8")));
            if (!function) throw std::runtime_error("missing tiled attention shader");
            tile8_pipe = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
            if (!tile8_pipe) fail("tiled attention pipeline", error);
            if (tile8_pipe->threadExecutionWidth() != 32 || tile8_pipe->maxTotalThreadsPerThreadgroup() < 128)
                throw std::runtime_error("tiled attention requires four 32-lane SIMD groups");
        }
        if (output_head != tied_weight) {
            auto function = NS::TransferPtr(library->newFunction(string("matvec_group64")));
            if (!function) throw std::runtime_error("missing INT4 output shader");
            int4_head_pipe = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
            if (!int4_head_pipe) fail("INT4 output pipeline", error);
            if (int4_head_pipe->threadExecutionWidth() != 32 || int4_head_pipe->maxTotalThreadsPerThreadgroup() < 64)
                throw std::runtime_error("INT4 output requires two 32-lane SIMD groups");
        }
        const char* names[] = {
            int4 ? "embed_group64" : planar_q8 ? "embed_q8_planar" : model.c.quantized() ? "embed_q8" : "embed_bf16",
            int4 ? "matvec_group64" : planar_q8 ? "matvec_q8_planar" : q8_gemv_packed ? "matvec_q8_packed"
                      : model.c.quantized() ? "matvec_q8" : "matvec_bf16",
            "rms_norm", "rope", "copy_values", "attention_scores", "softmax",
            "attention_context", "residual_add", "swiglu",
            "sigmoid_gate", "delta_conv", "delta_l2", "delta_decay", "delta_recur",
            planar_q8 ? "matmul_q8_planar" : "matmul_bf16", "delta_recur_block",
            "mlp_gate_up_q8", "matvec_q8_split", "matvec_q8_planar_simd", "argmax_tiles", "argmax_finish",
            "matvec_bf16_simd", "topk_tiles", "topk_finish",
            "residual_norm", "attention_prep", "attention_step", "delta_conv_norm", "delta_recur_gates",
            "attention_split", "attention_merge"
        };
        static_assert(std::size(names) == size_t(Op::Count));
        for (size_t i = 0; i < pipes.size(); ++i) {
            bool argmax_pipe = i == size_t(Op::ArgmaxTiles) || i == size_t(Op::ArgmaxFinish);
            bool topk_pipe = i == size_t(Op::TopKTiles) || i == size_t(Op::TopKFinish);
            if ((argmax_pipe && !argmax) || (topk_pipe && !topk)) continue;
            if (i >= size_t(Op::ResidualNorm) && !fuse_decode) continue;
            if (i >= size_t(Op::AttentionSplit) && !flash_decode) continue;
            if (i == size_t(Op::Bf16SimdMatvec) && !bf16_gemv) continue;
            if (i == size_t(Op::FusedMlp) && !q8_fused_mlp) continue;
            if (i == size_t(Op::PlanarSimdMatvec) && !planar_q8) continue;
            if (i == size_t(Op::SplitMatvec) && !(q8_lm_head_split || (q8_fast && !planar_q8))) continue;
            auto function = NS::TransferPtr(library->newFunction(string(names[i])));
            if (!function) throw std::runtime_error(std::string("missing Metal shader ") + names[i]);
            pipes[i] = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
            if (!pipes[i]) fail(names[i], error);
            if (i == size_t(Op::Bf16SimdMatvec) &&
                (pipes[i]->threadExecutionWidth() != 32 || pipes[i]->maxTotalThreadsPerThreadgroup() < 64))
                throw std::runtime_error("BF16 SIMD GEMV requires two 32-lane SIMD groups");
            if (argmax_pipe || topk_pipe) {
                if (pipes[i]->threadExecutionWidth() != 32 || pipes[i]->maxTotalThreadsPerThreadgroup() < 128)
                    throw std::runtime_error("GPU sampling requires four 32-lane SIMD groups");
            }
            if ((i == size_t(Op::AttentionStep) || i == size_t(Op::AttentionSplit) || i == size_t(Op::AttentionMerge) ||
                 (i == size_t(Op::Matmul) && planar_q8)) &&
                (pipes[i]->threadExecutionWidth() != 32 || pipes[i]->maxTotalThreadsPerThreadgroup() < 128))
                throw std::runtime_error("fused attention and planar Q8 GEMM require four 32-lane SIMD groups");
            if (i == size_t(Op::DeltaGates) && pipes[i]->threadExecutionWidth() != 32)
                throw std::runtime_error("fused GDN gates require 32-lane SIMD groups");
        }
        if (int4 && (pipes[size_t(Op::Matvec)]->threadExecutionWidth() != 32 ||
                     pipes[size_t(Op::Matvec)]->maxTotalThreadsPerThreadgroup() < 64))
            throw std::runtime_error("INT4 GEMV requires two 32-lane SIMD groups");
        if (q8_gemv_packed && pipes[size_t(Op::Matvec)]->threadExecutionWidth() != 32)
            throw std::runtime_error("packed Q8 GEMV requires 32 SIMD lanes");
        if (planar_q8 || q8_lm_head_split || q8_fast) {
            auto* pipeline = pipes[size_t(planar_q8 ? Op::Matvec : Op::SplitMatvec)].get();
            if (pipeline->threadExecutionWidth() != 32 || pipeline->maxTotalThreadsPerThreadgroup() < 128)
                throw std::runtime_error("split Q8 GEMV requires four 32-lane SIMD groups");
        }
        if (planar_q8) {
            auto* pipeline = pipes[size_t(Op::PlanarSimdMatvec)].get();
            if (pipeline->threadExecutionWidth() != 32 || pipeline->maxTotalThreadsPerThreadgroup() < 64)
                throw std::runtime_error("planar SIMD Q8 GEMV requires two 32-lane SIMD groups");
        }
    }

    static NS::String* string(const char* s) { return NS::String::string(s, NS::UTF8StringEncoding); }
    [[noreturn]] static void fail(const char* message, NS::Error* error) {
        throw std::runtime_error(std::string(message) + (error ? std::string(": ") +
                                 error->localizedDescription()->utf8String() : ""));
    }

    float* data() { return static_cast<float*>(scratch->contents()); }

    void init_budget() {
        if (!device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary))
            throw std::runtime_error("Metal stage-boundary counter sampling unavailable");
        auto* sets = device->counterSets();
        for (NS::UInteger i = 0; sets && i < sets->count(); ++i) {
            auto* set = sets->object<MTL::CounterSet>(i);
            if (!set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) continue;
            auto desc = NS::TransferPtr(MTL::CounterSampleBufferDescriptor::alloc()->init());
            desc->setCounterSet(set);
            desc->setStorageMode(MTL::StorageModeShared);
            desc->setSampleCount(2 * max_timed_passes);
            NS::Error* error = nullptr;
            timestamps = NS::TransferPtr(device->newCounterSampleBuffer(desc.get(), &error));
            if (!timestamps) fail("cannot allocate GPU timestamp counters", error);
            return;
        }
        throw std::runtime_error("Metal timestamp counter set unavailable");
    }

    void open_encoder(Pass pass, Op op = Op::Count) {
        auto dispatch = q8_fast && !submit_per_op() ? MTL::DispatchTypeConcurrent : MTL::DispatchTypeSerial;
        if (pass == Pass::Other) {
            encoder = dispatch == MTL::DispatchTypeConcurrent
                ? command->computeCommandEncoder(dispatch) : command->computeCommandEncoder();
        } else {
            if (timed_pass_count == timed_passes.size())
                throw std::runtime_error("decode budget timestamp buffer is full");
            auto desc = NS::TransferPtr(MTL::ComputePassDescriptor::alloc()->init());
            desc->setDispatchType(dispatch);
            auto* attachment = desc->sampleBufferAttachments()->object(0);
            attachment->setSampleBuffer(timestamps.get());
            attachment->setStartOfEncoderSampleIndex(2 * timed_pass_count);
            attachment->setEndOfEncoderSampleIndex(2 * timed_pass_count + 1);
            timed_ops[timed_pass_count] = op;
            timed_passes[timed_pass_count++] = pass;
            encoder = command->computeCommandEncoder(desc.get());
        }
        if (!encoder) throw std::runtime_error("cannot create Metal compute encoder");
        encoder->setBuffer(scratch.get(), 0, 0);
        encoder->setBuffer(weights.get(), 0, 1);
        current_pass = pass;
    }

    void open_command() {
        if (stats) encoding_start = Clock::now();
        command = queue->commandBuffer();
        if (!command) throw std::runtime_error("cannot create Metal command buffer");
        if (profile && profile->detailed_budget()) encoder = nullptr;
        else open_encoder(Pass::Other);
    }
    void submit(Op op = Op::Count) {
        encoder->endEncoding();
        bool budget = profile && profile->budget;
        if (budget) device->sampleTimestamps(&cpu_before, &gpu_before);
        command->commit();
        if (stats) {
            stats->encode_ms += elapsed_ms(encoding_start);
            ++stats->command_buffers;
        }
        wait(command, op, budget);
    }

    void wait(MTL::CommandBuffer* submitted, Op op = Op::Count, bool budget = false) {
        auto wait_start = stats ? Clock::now() : Clock::time_point{};
        submitted->waitUntilCompleted();
        if (budget) device->sampleTimestamps(&cpu_after, &gpu_after);
        if (stats) {
            ++stats->syncs;
            stats->wait_ms += elapsed_ms(wait_start);
        }
        if (submitted->status() != MTL::CommandBufferStatusCompleted)
            fail("Metal command failed", submitted->error());
        if (stats || profile) {
            double start = submitted->GPUStartTime(), end = submitted->GPUEndTime();
            if (start > 0 && end >= start) {
                double ms = (end - start) * 1000;
                if (stats) {
                    stats->gpu_ms += ms;
                    ++stats->gpu_timed_buffers;
                }
                if (budget) profile->gpu_ms += ms;
                else if (profile) profile->add(op, lm_head, ms);
            } else if (profile) {
                throw std::runtime_error("Metal GPU command timestamps unavailable");
            }
        }
    }
    bool submit_per_op() const { return step || (profile && profile->per_op); }

    void begin() {
        token_pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        lm_head = false;
        timed_pass_count = 0;
        if (!submit_per_op()) open_command();
    }
    void begin_lm_head() {
        if (!submit_per_op() && !profile->budget) {
            submit();
            open_command();
        }
        lm_head = true;
    }
    void end() {
        if (!submit_per_op()) submit();
        token_pool = {};
    }

    NS::SharedPtr<MTL::CommandBuffer> finish_encoding() {
        encoder->endEncoding();
        if (stats) stats->encode_ms += elapsed_ms(encoding_start);
        auto prepared = NS::RetainPtr(command);
        token_pool = {};
        return prepared;
    }

    void submit_async(MTL::CommandBuffer* prepared) {
        auto start = stats ? Clock::now() : Clock::time_point{};
        prepared->commit();
        if (stats) {
            ++stats->command_buffers;
            stats->encode_ms += elapsed_ms(start);
        }
    }

    void collect_budget() {
        auto read_start = Clock::now();
        auto read_pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto* data = timestamps->resolveCounterRange(NS::Range(0, 2 * timed_pass_count));
        if (!timed_pass_count || !data ||
            data->length() != 2 * timed_pass_count * sizeof(MTL::CounterResultTimestamp) ||
            cpu_after <= cpu_before || gpu_after <= gpu_before)
            throw std::runtime_error("cannot resolve Metal timestamp counters");
        // The bundled metal-cpp NSData wrapper lacks the immutable bytes accessor.
        auto bytes = reinterpret_cast<const void* (*)(const void*, SEL)>(objc_msgSend);
        auto* samples = static_cast<const MTL::CounterResultTimestamp*>(bytes(data, sel_registerName("bytes")));
        const double ms_per_tick = double(cpu_after - cpu_before) / double(gpu_after - gpu_before) / 1e6;
        auto previous_end = gpu_before;
        for (size_t i = 0; i < timed_pass_count; ++i) {
            const auto start = samples[2 * i].timestamp, end = samples[2 * i + 1].timestamp;
            if (start < previous_end || end <= start || end > gpu_after)
                throw std::runtime_error("invalid Metal timestamp sample");
            previous_end = end;
            double ms = double(end - start) * ms_per_tick;
            switch (timed_passes[i]) {
                case Pass::Head: profile->lm_head_ms += ms; break;
                case Pass::BodyGemv: profile->body_gemv_ms += ms; break;
                case Pass::Gdn: profile->gdn_ms += ms; break;
                case Pass::Attention: profile->attention_ms += ms; break;
                case Pass::Misc: profile->misc_ms += ms; break;
                case Pass::Other: break;
            }
            Op op = timed_ops[i];
            if (op != Op::Count) {
                profile->op_ms[size_t(op)] += ms;
                ++profile->op_calls[size_t(op)];
            }
        }
        profile->sampled_passes += static_cast<U>(timed_pass_count);
        read_pool = {};
        profile->counter_read_ms += elapsed_ms(read_start);
    }

    Pass profile_pass(Op op) const {
        if (lm_head) return Pass::Head;
        if (op == Op::Matmul || op == Op::Matvec || op == Op::SplitMatvec || op == Op::PlanarSimdMatvec)
            return Pass::BodyGemv;
        if (!profile->detailed_budget()) return Pass::Other;
        switch (op) {
            case Op::Conv: case Op::Decay: case Op::Delta: case Op::DeltaBlock: case Op::ConvNorm: case Op::DeltaGates:
                return Pass::Gdn;
            case Op::Copy: case Op::Scores: case Op::Softmax: case Op::Context: case Op::SigmoidGate:
            case Op::AttentionPrep: case Op::AttentionStep:
            case Op::AttentionSplit: case Op::AttentionMerge:
                return Pass::Attention;
            default:
                return Pass::Misc;
        }
    }

    void run(Op op, Args a, U count, bool finish_group = true) {
        // Small gate projections use the original geometry rather than a cross-group reduction.
        bool int4_head = op == Op::Matvec && int4_head_pipe && a.w == output_head;
        if (int4_head) {
            a.tokens = 4;
        } else if (op == Op::Matvec) {
            if (bf16_gemv && a.n % 128 == 0 && count >= 128) op = Op::Bf16SimdMatvec;
            else if (planar_q8 && a.n % 256 == 0 && count >= 128) op = Op::PlanarSimdMatvec;
            else if (q8_fast && !planar_q8 && count >= 128) op = Op::SplitMatvec;
        }
        if (submit_per_op()) open_command();
        if (profile && profile->budget) {
            Pass pass = profile_pass(op);
            bool kernels = profile->kernel_passes();
            if (!encoder || pass != current_pass || kernels) {
                // The directly bound shared buffers are hazard-tracked between passes.
                if (encoder) encoder->endEncoding();
                open_encoder(pass, kernels ? op : Op::Count);
            }
        }
        auto* pipeline = int4_head ? int4_head_pipe.get() : pipes[size_t(op)].get();
        bool tiled = op == Op::Matmul && planar_q8 && (a.p == 32 || a.p <= 8) && count % 16 == 0;
        if (tiled) pipeline = a.p == 32 ? chunk32_pipe.get() : chunk8_pipe.get();
        if (op == Op::AttentionSplit && a.tokens && (a.p - 1) % 8 == 0 && a.n % 8 == 0 &&
            count % (8 * a.tokens * a.aux) == 0) {
            pipeline = tile8_pipe.get();
            count /= 8;
        }
        a.count = count;
        if (int4 && (op == Op::Embed || op == Op::Matvec || op == Op::Matmul))
            a.tokens = a.w == tied_weight ? tied_bits : 4;
        if (stats) ++stats->dispatches;
        encoder->setComputePipelineState(pipeline);
        encoder->setBytes(&a, sizeof(a), 2);
        NS::UInteger width = pipeline->threadExecutionWidth();
        if (op == Op::Norm || op == Op::ResidualNorm || op == Op::AttentionPrep || op == Op::ConvNorm) {
            encoder->dispatchThreadgroups(MTL::Size(count, 1, 1), MTL::Size(width, 1, 1));
        } else if (op == Op::ArgmaxTiles || op == Op::ArgmaxFinish ||
                   op == Op::TopKTiles || op == Op::TopKFinish || op == Op::AttentionStep ||
                   op == Op::AttentionSplit || op == Op::AttentionMerge) {
            encoder->dispatchThreadgroups(MTL::Size(count, 1, 1), MTL::Size(128, 1, 1));
        } else if (op == Op::PlanarSimdMatvec || op == Op::Bf16SimdMatvec || (op == Op::Matvec && (int4 || int4_head))) {
            encoder->dispatchThreadgroups(MTL::Size((count + 7) / 8, 1, 1), MTL::Size(64, 1, 1));
        } else if (op == Op::SplitMatvec || (op == Op::Matvec && planar_q8)) {
            encoder->dispatchThreadgroups(MTL::Size((count + 1) / 2, 1, 1), MTL::Size(128, 1, 1));
        } else if (op == Op::Matvec || op == Op::FusedMlp) {
            constexpr U simdgroups = 4;
            U rows_per_group = op == Op::Matvec && q8_gemv_packed ? 4 * simdgroups : simdgroups;
            encoder->dispatchThreadgroups(MTL::Size((count + rows_per_group - 1) / rows_per_group, 1, 1),
                                          MTL::Size(width * simdgroups, 1, 1));
        } else if (tiled) {
            encoder->dispatchThreadgroups(MTL::Size(count / 16, 1, 1), MTL::Size(32, 1, 1));
        } else if (op == Op::Matmul) {
            U token_tile = planar_q8 ? 16 : 8;
            encoder->dispatchThreadgroups(MTL::Size((count + 15) / 16, (a.p + token_tile - 1) / token_tile, 1),
                                          MTL::Size(128, 1, 1));
        } else if (op == Op::DeltaBlock) {
            if (width != 32) throw std::runtime_error("Gated DeltaNet block kernel requires 32 SIMD lanes");
            constexpr U lanes = 128;
            encoder->dispatchThreadgroups(MTL::Size((count * 8 + lanes - 1) / lanes, 1, 1),
                                          MTL::Size(lanes, 1, 1));
        } else {
            encoder->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(width, 1, 1));
        }
        if (submit_per_op()) submit(op);
        else if (!q8_fast || finish_group) {
            encoder->memoryBarrier(MTL::BarrierScopeBuffers);
            if (stats) ++stats->barriers;
        }
    }
};
