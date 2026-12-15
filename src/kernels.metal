#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Args {
    uint out, x, y, w, n, count, p, groups, stride, aux, tokens;
    float eps;
    uint scale_offset, scratch0, scratch1, scratch2;
};

inline float unpack_fp32(device const uchar* w, uint index) {
    return reinterpret_cast<device const float*>(w)[index];
}

inline float gated_silu(float x) { return x / (1.0f + exp(-x)); }

inline float softplus_fp32(float x) {
    if (x > 20.0f) return x;
    float e = exp(x), u = 1.0f + e;
    return u == 1.0f ? e : log(u) * (e / (u - 1.0f));
}

inline float unpack_bf16(device const uchar* w, uint index) {
    return as_type<float>(uint(reinterpret_cast<device const ushort*>(w)[index]) << 16);
}

struct Q8Block {
    float scale;
    char values[32];
};

inline float unpack_q8(device const uchar* w, uint index) {
    device const Q8Block& block = reinterpret_cast<device const Q8Block*>(w)[index / 32];
    return block.scale * float(block.values[index % 32]);
}

inline uint embed_token(device const float* s, constant Args& a) {
    return a.groups ? reinterpret_cast<device const uint*>(s)[a.y] : a.p;
}

inline float unpack_group64(device const uchar* w, uint index, uint elements, uint bits) {
    int value;
    if (bits == 8) {
        value = int(reinterpret_cast<device const char*>(w)[index]);
    } else {
        uint code = (w[index / 2] >> ((index % 2) * 4)) & 15;
        if (bits == 6) code |= ((w[elements / 2 + index / 4] >> ((index % 4) * 2)) & 3) << 4;
        value = int(code) - (1 << (bits - 1));
    }
    return float(value) * unpack_fp32(w + elements / 8 * bits, index / 64);
}

kernel void embed_group64(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                           constant Args& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint index = embed_token(s, a) * a.n + i;
    s[a.out + i] = unpack_group64(w + a.w, index, a.aux * a.n, a.tokens);
}

kernel void embed_bf16(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                       constant Args& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    s[a.out + i] = unpack_bf16(w + a.w, embed_token(s, a) * a.n + i);
}

kernel void embed_q8(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                     constant Args& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    s[a.out + i] = unpack_q8(w + a.w, embed_token(s, a) * a.n + i);
}

kernel void embed_q8_planar(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                            constant Args& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device const char* values = reinterpret_cast<device const char*>(w + a.w);
    device const float* scales = reinterpret_cast<device const float*>(values + a.aux * a.n);
    uint index = embed_token(s, a) * a.n + i;
    s[a.out + i] = float(values[index]) * scales[index / 32];
}

struct TokenCandidate {
    float value;
    uint token;
};

inline TokenCandidate best_token(TokenCandidate a, TokenCandidate b) {
    return b.value > a.value || (b.value == a.value && b.token < a.token) ? b : a;
}

inline TokenCandidate reduce_tokens(TokenCandidate best, threadgroup TokenCandidate* partial,
                                    uint lane, uint simd) {
    for (ushort step = 16; step != 0; step /= 2) {
        TokenCandidate other{simd_shuffle_down(best.value, step), simd_shuffle_down(best.token, step)};
        if (lane + step < 32) best = best_token(best, other);
    }
    if (lane == 0) partial[simd] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return best_token(best_token(partial[0], partial[1]), best_token(partial[2], partial[3]));
}

kernel void argmax_tiles(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup TokenCandidate partial[4];
    uint base = group * 1024, end = min(base + 1024, a.n);
    TokenCandidate best{-INFINITY, 0xffffffff};
    for (uint i = base + tid; i < end; i += 128)
        best = best_token(best, {s[a.x + i], i});
    best = reduce_tokens(best, partial, lane, simd);
    if (tid == 0) s[a.out + group] = best.token == 0xffffffff ? -1.0f : float(best.token);
}

kernel void argmax_finish(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
    // std::max_element keeps the first token if its score is NaN.
    if (isnan(s[a.x])) {
        if (tid == 0) reinterpret_cast<device uint*>(s)[a.out] = 0;
        return;
    }
    threadgroup TokenCandidate partial[4];
    TokenCandidate best{-INFINITY, 0xffffffff};
    for (uint i = tid; i < a.n; i += 128) {
        float selected = s[a.y + i];
        if (selected >= 0.0f) {
            uint token = uint(selected);
            best = best_token(best, {s[a.x + token], token});
        }
    }
    best = reduce_tokens(best, partial, lane, simd);
    if (tid == 0) reinterpret_cast<device uint*>(s)[a.out] = best.token;
}

inline bool after_token(TokenCandidate candidate, TokenCandidate previous) {
    return candidate.value < previous.value ||
        (candidate.value == previous.value && candidate.token > previous.token);
}

kernel void topk_tiles(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                       uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup TokenCandidate partial[4];
    uint base = group * 1024, end = min(base + 1024, a.n);
    TokenCandidate previous{INFINITY, 0}, best;
    for (uint rank = 0; rank < a.groups; ++rank) {
        best = {-INFINITY, 0xffffffff};
        for (uint i = base + tid; i < end; i += 128) {
            TokenCandidate candidate{s[a.x + i], i};
            if (rank == 0 || after_token(candidate, previous)) best = best_token(best, candidate);
        }
        best = reduce_tokens(best, partial, lane, simd);
        if (tid == 0)
            s[a.out + group * a.groups + rank] = best.token == 0xffffffff ? -1.0f : float(best.token);
        previous = best;
        // All lanes must finish reading partial before the next reduction writes to it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline uint sample_hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

kernel void topk_finish(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup TokenCandidate partial[4];
    TokenCandidate previous{INFINITY, 0}, sampled{-INFINITY, 0xffffffff};
    float maximum = 0.0f;
    for (uint rank = 0; rank < a.groups; ++rank) {
        TokenCandidate best{-INFINITY, 0xffffffff};
        for (uint i = tid; i < a.n; i += 128) {
            float slot = s[a.y + i];
            if (slot < 0.0f) continue;
            uint token = uint(slot);
            TokenCandidate candidate{s[a.x + token], token};
            if (rank == 0 || after_token(candidate, previous)) best = best_token(best, candidate);
        }
        best = reduce_tokens(best, partial, lane, simd);
        if (best.token == 0xffffffff) break;
        previous = best;
        if (tid == 0) {
            if (rank == 0) maximum = best.value;
            // Gumbel-max samples the softmax of the retained logits at temperature 1.
            uint random_bits = sample_hash(a.w ^ (a.p * 0x9e3779b9u + rank));
            float uniform = (float(random_bits >> 9) + 0.5f) * (1.0f / 8388608.0f);
            float centered = best.value == maximum ? 0.0f : best.value - maximum;
            sampled = best_token(sampled, {centered - log(-log(uniform)), best.token});
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) reinterpret_cast<device uint*>(s)[a.out] = sampled.token == 0xffffffff ? 0 : sampled.token;
}

template <bool quantized>
inline void matvec_row(device float* s, device const uchar* w, constant Args& a,
                       uint row, uint lane, uint width) {
    if (row >= a.count) return;
    float sum = 0.0f;
    for (uint i = lane; i < a.n; i += width) {
        uint index = row * a.n + i;
        float weight = quantized ? unpack_q8(w + a.w, index) : unpack_bf16(w + a.w, index);
        sum += s[a.x + i] * weight;
    }
    sum = simd_sum(sum);
    if (lane == 0) s[a.out + row] = sum;
}

kernel void matvec_bf16(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                        constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint width [[threads_per_simdgroup]]) {
    matvec_row<false>(s, w, a, 4 * group + simd, lane, width);
}

// Reuse each FP32 activation vector for four BF16 rows before the SIMD reduction.
kernel void matvec_bf16_simd(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                             constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint first_row = group * 8 + simd * 4;
    if (first_row >= a.count) return;
    uint rows = min(4u, a.count - first_row);
    uint vectors_per_row = a.n / 4;
    device const ushort4* weights = reinterpret_cast<device const ushort4*>(w + a.w);
    device const packed_float4* input = reinterpret_cast<device const packed_float4*>(s + a.x);
    uint offsets[4];
    float sum[4] = {};
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        offsets[i] = (first_row + min(i, rows - 1)) * vectors_per_row;
    for (uint v = lane; v < vectors_per_row; v += 32) {
        float4 x = float4(input[v]);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            float4 values = as_type<float4>(uint4(weights[offsets[i] + v]) << 16);
            sum[i] += dot(x, values);
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        float value = simd_sum(sum[i]);
        if (lane == 0 && i < rows) s[a.out + first_row + i] = value;
    }
}

kernel void matvec_q8(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                      constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint width [[threads_per_simdgroup]]) {
    matvec_row<true>(s, w, a, 4 * group + simd, lane, width);
}

// Eight lanes cover one Q8 block of 32 weights. Each SIMD group covers four rows.
kernel void matvec_q8_packed(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                             constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = 16 * group + 4 * simd + lane / 8;
    if (row >= a.count) return;
    uint lane_in_row = lane % 8;
    uint blocks_per_row = a.n / 32;
    device const Q8Block* blocks = reinterpret_cast<device const Q8Block*>(w + a.w)
                                  + row * blocks_per_row;
    device const packed_float4* input = reinterpret_cast<device const packed_float4*>(s + a.x);
    float sum = 0.0f;
    for (uint block = 0; block < blocks_per_row; ++block) {
        device const char4* values = reinterpret_cast<device const char4*>(blocks[block].values);
        float4 x = float4(input[block * 8 + lane_in_row]);
        sum += blocks[block].scale * dot(float4(values[lane_in_row]), x);
    }
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 1);
    if (lane_in_row == 0) s[a.out + row] = sum;
}

// Four SIMD groups split the columns of two output rows.
kernel void matvec_q8_split(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                             constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[2][4];
    uint row = group * 2;
    uint blocks_per_row = a.n / 32;
    device const Q8Block* weights = reinterpret_cast<device const Q8Block*>(w + a.w);
    device const Q8Block* first = weights + row * blocks_per_row;
    // For an odd output size, reuse the first row and skip the extra write.
    device const Q8Block* second = weights + min(row + 1, a.count - 1) * blocks_per_row;
    uint offset = (lane % 4) * 8;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint block = simd * 8 + lane / 4; block < blocks_per_row; block += 32) {
        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float x = s[a.x + block * 32 + offset + j];
            dot0 += x * float(first[block].values[offset + j]);
            dot1 += x * float(second[block].values[offset + j]);
        }
        sum0 += dot0 * first[block].scale;
        sum1 += dot1 * second[block].scale;
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0) {
        partial[0][simd] = sum0;
        partial[1][simd] = sum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane < 2 && row + lane < a.count) {
        s[a.out + row + lane] = partial[lane][0] + partial[lane][1] + partial[lane][2] + partial[lane][3];
    }
}

inline float planar_q8_dot8(uint2 packed, float4 x0, float4 x1) {
    return dot(float4(as_type<char4>(packed.x)), x0) + dot(float4(as_type<char4>(packed.y)), x1);
}

// The packed bytes form a contiguous plane, with a separate plane of block scales.
kernel void matvec_q8_planar(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                             constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[2][4];
    uint row = group * 2, next_row = min(row + 1, a.count - 1);
    uint blocks_per_row = a.n / 32;
    device const uchar* weights = w + a.w;
    device const float* scales = reinterpret_cast<device const float*>(a.scale_offset
        ? w + a.scale_offset : weights + a.count * a.n);
    device const uint2* first = reinterpret_cast<device const uint2*>(weights + row * a.n);
    device const uint2* second = reinterpret_cast<device const uint2*>(weights + next_row * a.n);
    device const packed_float4* input = reinterpret_cast<device const packed_float4*>(s + a.x);
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint block = simd * 8 + lane / 4; block < blocks_per_row; block += 32) {
        uint vector = block * 4 + lane % 4;
        float4 x0 = float4(input[2 * vector]);
        float4 x1 = float4(input[2 * vector + 1]);
        uint2 w0 = first[vector], w1 = second[vector];
        sum0 += planar_q8_dot8(w0, x0, x1) * scales[row * blocks_per_row + block];
        sum1 += planar_q8_dot8(w1, x0, x1) * scales[next_row * blocks_per_row + block];
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0) {
        partial[0][simd] = sum0;
        partial[1][simd] = sum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane < 2 && row + lane < a.count) {
        s[a.out + row + lane] = partial[lane][0] + partial[lane][1] + partial[lane][2] + partial[lane][3];
    }
}

// Four rows per SIMD group, adapted from MLX qmv_fast's thread mapping.
kernel void matvec_q8_planar_simd(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                                  constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint first_row = group * 8 + simd * 4;
    if (first_row >= a.count) return;

    device const uchar* matrix = w + a.w;
    device const float* scales = reinterpret_cast<device const float*>(a.scale_offset
        ? w + a.scale_offset : matrix + a.count * a.n);
    device const packed_float4* input = reinterpret_cast<device const packed_float4*>(s + a.x);
    uint vectors_per_row = a.n / 8, blocks_per_row = a.n / 32;
    uint rows = min(4u, a.count - first_row);
    device const uint2* weights[4];
    device const float* row_scales[4];
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint row = first_row + min(i, rows - 1);
        weights[i] = reinterpret_cast<device const uint2*>(matrix + row * a.n);
        row_scales[i] = scales + row * blocks_per_row;
    }

    // The host selects this kernel only for inputs divisible by 256.
    for (uint v = lane; v < vectors_per_row; v += 32) {
        float4 x0 = float4(input[2 * v]), x1 = float4(input[2 * v + 1]);
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            sum[i] += planar_q8_dot8(weights[i][v], x0, x1) * row_scales[i][v / 4];
    }

    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        float value = simd_sum(sum[i]);
        if (lane == 0 && i < rows) s[a.out + first_row + i] = value;
    }
}

inline float4 unpack_nibbles(uint packed, uint4 shifts, ushort high, uint4 high_shifts, uint bits) {
    uint4 code = (uint4(packed) >> shifts) & 15;
    if (bits == 6) code |= ((uint4(high) >> high_shifts) & 3) << 4;
    return float4(code) - float(1 << (bits - 1));
}

kernel void matvec_group64(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                           constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint first_row = group * 8 + simd * 4;
    if (first_row >= a.count) return;
    uint rows = min(4u, a.count - first_row), elements = a.count * a.n;
    uint bits = a.tokens, vectors_per_row = a.n / 8;
    device const uchar* matrix = w + a.w;
    device const uint* low = reinterpret_cast<device const uint*>(matrix);
    device const ushort* high = reinterpret_cast<device const ushort*>(matrix + elements / 2);
    device const uint2* bytes = reinterpret_cast<device const uint2*>(matrix);
    device const float* scales = reinterpret_cast<device const float*>(matrix + elements / 8 * bits);
    device const packed_float4* input = reinterpret_cast<device const packed_float4*>(s + a.x);
    uint offsets[4];
    float sums[4] = {};
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        offsets[i] = (first_row + min(i, rows - 1)) * vectors_per_row;
    for (uint v = lane; v < vectors_per_row; v += 32) {
        float4 x0 = float4(input[2 * v]), x1 = float4(input[2 * v + 1]);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint k = offsets[i] + v;
            float value;
            if (bits == 8) {
                value = planar_q8_dot8(bytes[k], x0, x1);
            } else {
                uint packed = low[k];
                ushort hi = bits == 6 ? high[k] : 0;
                value = dot(unpack_nibbles(packed, uint4(0, 4, 8, 12), hi, uint4(0, 2, 4, 6), bits), x0)
                      + dot(unpack_nibbles(packed, uint4(16, 20, 24, 28), hi, uint4(8, 10, 12, 14), bits), x1);
            }
            sums[i] += value * scales[k / 8];
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        float value = simd_sum(sums[i]);
        if (lane == 0 && i < rows) s[a.out + first_row + i] = value;
    }
}

// One SIMD group computes both projections for one SwiGLU channel.
kernel void mlp_gate_up_q8(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                           constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint width [[threads_per_simdgroup]]) {
    uint row = 4 * group + simd;
    if (row >= a.count) return;
    float gate = 0.0f, up = 0.0f;
    for (uint i = lane; i < a.n; i += width) {
        uint index = row * a.n + i;
        float x = s[a.x + i];
        gate += x * unpack_q8(w + a.w, index);
        up += x * unpack_q8(w + a.aux, index);
    }
    gate = simd_sum(gate);
    up = simd_sum(up);
    if (lane == 0) s[a.out + row] = gated_silu(gate) * up;
}

// One threadgroup computes 8 token rows by 16 output channels.
kernel void matmul_bf16(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                        constant Args& a [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float weights[16][16], inputs[8][16];
    uint local_row = lane % 16, local_token = lane / 16;
    uint row = group.x * 16 + local_row, token = group.y * 8 + local_token;
    float sum = 0.0f;
    for (uint begin = 0; begin < a.n; begin += 16) {
        uint col = begin + local_row;
        for (uint i = local_token; i < 16; i += 8) {
            uint weight_row = group.x * 16 + i;
            weights[i][local_row] = weight_row < a.count && col < a.n
                ? (a.tokens ? unpack_group64(w + a.w, weight_row * a.n + col, a.count * a.n, a.tokens)
                            : unpack_bf16(w + a.w, weight_row * a.n + col)) : 0.0f;
        }
        inputs[local_token][local_row] = token < a.p && col < a.n
            ? s[a.x + token * a.n + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; ++k) sum += inputs[local_token][k] * weights[local_row][k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < a.count && token < a.p) s[a.out + token * a.count + row] = sum;
}

// Each SIMD group dequantizes a 16-channel weight tile once for all
// queries. Pad only the partial 8-row tail, never read past the chunk.
template<uint Rows>
inline void q8_tile(device float* s, device const uchar* w, constant Args& a,
                    uint group, uint tid, threadgroup float4 (*tile)[8],
                    threadgroup float* scratch) {
    uint first = group * 16;
    device const uint4* weights = reinterpret_cast<device const uint4*>(w + a.w);
    device const float* scales = reinterpret_cast<device const float*>(w +
        (a.scale_offset ? a.scale_offset : a.w + a.count * a.n));
    simdgroup_float8x8 c[Rows / 8][2];
    #pragma unroll
    for (uint r = 0; r < Rows / 8; ++r)
        c[r][0] = c[r][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint base = 0; base < a.n; base += 32) {
        uint r = tid / 2, col = tid % 2 * 4;
        uint off = (first + r) * a.n + base;
        uint4 v = weights[off / 16 + tid % 2];
        float scale = scales[off / 32];
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            tile[r][col + j] = float4(as_type<char4>(v[j])) * scale;
        if (Rows == 8) {
            #pragma unroll
            for (uint t = 0; t < 8; ++t)
                scratch[t * 32 + tid] = t < a.p ? s[a.x + t * a.n + base + tid] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 y0, y1;
            simdgroup_load(y0, reinterpret_cast<threadgroup float*>(&tile[0][k / 4]), 32, ulong2(0), true);
            simdgroup_load(y1, reinterpret_cast<threadgroup float*>(&tile[8][k / 4]), 32, ulong2(0), true);
            #pragma unroll
            for (uint r = 0; r < Rows / 8; ++r) {
                simdgroup_float8x8 x;
                if (Rows == 8) simdgroup_load(x, scratch + k, 32);
                else simdgroup_load(x, s + a.x + r * 8 * a.n + base + k, a.n);
                simdgroup_multiply_accumulate(c[r][0], x, y0, c[r][0]);
                simdgroup_multiply_accumulate(c[r][1], x, y1, c[r][1]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint r = 0; r < Rows / 8; ++r) {
        if (Rows == 8) {
            simdgroup_store(c[r][0], scratch, 16);
            simdgroup_store(c[r][1], scratch + 8, 16);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < a.p * 16; i += 32)
                s[a.out + (i / 16) * a.count + first + i % 16] = scratch[i];
            return;
        }
        device float* dst = s + a.out + r * 8 * a.count + first;
        simdgroup_store(c[r][0], dst, a.count);
        simdgroup_store(c[r][1], dst + 8, a.count);
    }
}

kernel void matmul_q8_chunk32(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                              constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 tile[16][8];
    threadgroup float scratch[1];
    q8_tile<32>(s, w, a, group, tid, tile, scratch);
}

kernel void matmul_q8_chunk8(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                              constant Args& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 tile[16][8];
    threadgroup float scratch[256];
    q8_tile<8>(s, w, a, group, tid, tile, scratch);
}

// A 16-token by 16-channel tile. Four SIMD groups each accumulate an FP32 8x8 subtile.
kernel void matmul_q8_planar(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                             constant Args& a [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float inputs[16][32], weights[16][32], output[16][16];
    uint tile_m = 8 * (simd / 2), tile_n = 8 * (simd % 2);
    simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8>(0.0f);
    device const char* quants = reinterpret_cast<device const char*>(w + a.w);
    device const float* scales = reinterpret_cast<device const float*>(w +
        (a.scale_offset ? a.scale_offset : a.w + a.count * a.n));

    for (uint begin = 0; begin < a.n; begin += 32) {
        for (uint i = tid; i < 16 * 32; i += 128) {
            uint row = i / 32, col = i % 32, k = begin + col;
            uint token = group.y * 16 + row, channel = group.x * 16 + row;
            inputs[row][col] = token < a.p && k < a.n ? s[a.x + token * a.n + k] : 0.0f;
            uint index = channel * a.n + k;
            weights[row][col] = channel < a.count && k < a.n
                ? float(quants[index]) * scales[index / 32] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 x, weight;
            simdgroup_load(x, &inputs[tile_m][k], 32);
            simdgroup_load(weight, &weights[tile_n][k], 32, ulong2(0), true);
            simdgroup_multiply_accumulate(sum, x, weight, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum, &output[tile_m][tile_n], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 16; i += 128) {
        uint row = i / 16, col = i % 16;
        uint token = group.y * 16 + row, channel = group.x * 16 + col;
        if (token < a.p && channel < a.count)
            s[a.out + token * a.count + channel] = output[row][col];
    }
}

kernel void rms_norm(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                     constant Args& a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    device float* out = s + a.out + row * a.n;
    device const float* x = s + a.x + row * a.n;
    uint aligned_offsets = a.n | a.x | a.out | (a.groups ? a.y : 0u);
    if ((aligned_offsets & 3u) == 0 && (a.w & 15u) == 0) {
        uint vectors = a.n / 4;
        device const float4* input = reinterpret_cast<device const float4*>(x);
        device float4* output = reinterpret_cast<device float4*>(out);
        device const float4* weights = reinterpret_cast<device const float4*>(w + a.w);
        float sum = 0.0f;
        for (uint i = lane; i < vectors; i += width) {
            float4 value = input[i];
            sum += dot(value, value);
        }
        sum = simd_sum(sum);
        float scale = 1.0f / sqrt(sum / float(a.n) + a.eps);
        for (uint i = lane; i < vectors; i += width) {
            float4 value = (input[i] * scale) * (weights[i] + float(a.p));
            if (a.groups) {
                device const float4* gate = reinterpret_cast<device const float4*>(s + a.y + row * a.n);
                float4 z = gate[i];
                value *= z / (1.0f + exp(-z));
            }
            output[i] = value;
        }
        return;
    }

    float sum = 0.0f;
    for (uint i = lane; i < a.n; i += width) sum += x[i] * x[i];
    sum = simd_sum(sum);
    float scale = 1.0f / sqrt(sum / float(a.n) + a.eps);
    for (uint i = lane; i < a.n; i += width) {
        float adjusted = unpack_fp32(w + a.w, i) + float(a.p);
        float normalized = (x[i] * scale) * adjusted;
        out[i] = a.groups ? normalized * gated_silu(s[a.y + row * a.n + i]) : normalized;
    }
}

kernel void residual_norm(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                          constant Args& a [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
                          uint width [[threads_per_simdgroup]]) {
    device packed_float4* residual = reinterpret_cast<device packed_float4*>(s + a.x);
    device const packed_float4* delta = reinterpret_cast<device const packed_float4*>(s + a.y);
    device packed_float4* norm = reinterpret_cast<device packed_float4*>(s + a.out);
    device const float4* weights = reinterpret_cast<device const float4*>(w + a.w);
    float sum = 0.0f;
    for (uint i = lane; i < a.n / 4; i += width) {
        float4 value = float4(residual[i]) + float4(delta[i]);
        residual[i] = packed_float4(value);
        sum += dot(value, value);
    }
    float scale = 1.0f / sqrt(simd_sum(sum) / float(a.n) + a.eps);
    for (uint i = lane; i < a.n / 4; i += width)
        norm[i] = packed_float4((float4(residual[i]) * scale) * (weights[i] + 1.0f));
}

kernel void attention_prep(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                           constant Args& a [[buffer(2)]], uint head [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    bool query = head < a.p;
    uint kv_head = query ? 0 : head - a.p;
    uint row = query ? head * 2 * a.n : kv_head * a.n;
    device const float* input = s + (query ? a.x : a.scratch2) + row;
    device float* output = s + (query ? a.out + head * a.n : a.y + row);
    device const uchar* weights = w + (query ? a.w : a.aux);
    float sum = 0.0f;
    for (uint i = lane; i < a.n; i += width) sum += input[i] * input[i];
    float scale = 1.0f / sqrt(simd_sum(sum) / float(a.n) + a.eps);
    uint half_dim = a.stride / 2;
    for (uint i = lane; i < a.n; i += width) {
        float value = (input[i] * scale) * (unpack_fp32(weights, i) + 1.0f);
        if (i < a.stride) {
            uint j = i % half_dim;
            bool second = i >= half_dim;
            uint partner = second ? j : j + half_dim;
            float other = (input[partner] * scale) * (unpack_fp32(weights, partner) + 1.0f);
            float t = s[a.scratch0 + j], c = s[a.tokens + j];
            value = second ? value * c + other * t : value * c - other * t;
        }
        output[i] = value;
        if (!query) s[a.scratch1 + row + i] = s[a.scratch2 + a.groups * a.n + row + i];
    }
}

kernel void attention_step(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                           uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[512];
    threadgroup float max_parts[4], sum_parts[4];
    uint head = a.tokens ? group % a.aux : group;
    uint causal = a.p + (a.tokens ? group / a.aux : 0);
    uint kv = (head / a.groups) * a.n;
    device const float* q = s + a.x + group * a.n;
    for (uint pos = simd; pos < causal; pos += 4) {
        device const float* key = s + a.y + pos * a.stride + kv;
        float dot_product = 0.0f;
        for (uint i = lane; i < a.n; i += 32) dot_product += q[i] * key[i];
        float score = simd_sum(dot_product) / sqrt(float(a.n));
        if (lane == 0) scores[pos] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum = -INFINITY;
    for (uint pos = tid; pos < causal; pos += 128) maximum = max(maximum, scores[pos]);
    maximum = simd_max(maximum);
    if (lane == 0) max_parts[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = max(max(max_parts[0], max_parts[1]), max(max_parts[2], max_parts[3]));
    float sum = 0.0f;
    for (uint pos = tid; pos < causal; pos += 128) {
        float probability = exp(scores[pos] - maximum);
        scores[pos] = probability;
        sum += probability;
    }
    sum = simd_sum(sum);
    if (lane == 0) sum_parts[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = (sum_parts[0] + sum_parts[1]) + (sum_parts[2] + sum_parts[3]);
    for (uint pos = tid; pos < causal; pos += 128) scores[pos] /= sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < a.n; i += 128) {
        float context = 0.0f;
        for (uint pos = 0; pos < causal; ++pos)
            context += scores[pos] * s[a.scratch0 + pos * a.stride + kv + i];
        uint gate_row = a.tokens ? group : 2 * head + 1;
        float gate = s[a.scratch1 + gate_row * a.n + i];
        s[a.out + group * a.n + i] = context / (1.0f + exp(-gate));
    }
}

// One group per query head and 64-position KV tile. A record holds max, mass, and the unnormalized output.
// 8 causal queries x 64 keys. Four SIMD groups share the normalized
// weights. Only complete 8-row chunks aligned to 8 KV positions enter here.
kernel void attention_tile8(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[8][64];
    uint tile = group % a.aux, head = (group / a.aux) % a.tokens;
    uint query = group / (a.aux * a.tokens) * 8;
    uint first = tile * 64, end = a.p - 1 + query + 8;
    uint row = query * a.tokens + head;
    uint step = a.tokens * a.aux * (a.n + 2);
    device float* partial = s + a.out + (row * a.aux + tile) * (a.n + 2);
    if (first >= end) {
        for (uint r = 0; r < 8; ++r)
            for (uint i = tid; i < a.n + 2; i += 128)
                partial[r * step + i] = i == 0 ? -INFINITY : 0.0f;
        return;
    }
    uint length = min(64u, end - first);
    uint kv = (head / a.groups) * a.n + first * a.stride;
    uint pitch = a.tokens * a.n;
    for (uint col = simd * 8; col < length; col += 32) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint k = 0; k < a.n; k += 8) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, s + a.x + row * a.n + k, pitch);
            simdgroup_load(y, s + a.y + kv + col * a.stride + k, a.stride, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, &scores[0][col], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = simd; r < 8; r += 4) {
        uint causal = min(64u, end - first - 7 + r);
        float scale = 1.0f / sqrt(float(a.n));
        float lo = lane < causal ? scores[r][lane] * scale : -INFINITY;
        float hi = lane + 32 < causal ? scores[r][lane + 32] * scale : -INFINITY;
        float maximum = simd_max(max(lo, hi));
        lo = exp(lo - maximum);
        hi = exp(hi - maximum);
        scores[r][lane] = lo;
        scores[r][lane + 32] = hi;
        float sum = simd_sum(lo + hi);
        if (!lane) {
            partial[r * step] = maximum;
            partial[r * step + 1] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = simd * 8; col < a.n; col += 32) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint k = 0; k < length; k += 8) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, &scores[0][k], 64);
            simdgroup_load(y, s + a.scratch0 + kv + k * a.stride + col, a.stride);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, partial + 2 + col, step);
    }
}

kernel void attention_split(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[64], max_parts[4], sum_parts[4];
    // For prefill the outer grid flattens [query, head]. Each query sees
    // only its own causal prefix, even when a chunk straddles a KV tile.
    uint row = group / a.aux, first = (group % a.aux) * 64;
    uint head = a.tokens ? row % a.tokens : row;
    uint causal = a.p + (a.tokens ? row / a.tokens : 0);
    device float* partial = s + a.out + group * (a.n + 2);
    if (first >= causal) {
        for (uint i = tid; i < a.n + 2; i += 128) partial[i] = i == 0 ? -INFINITY : 0.0f;
        return;
    }
    uint length = min(64u, causal - first);
    uint kv = (head / a.groups) * a.n;
    device const float* q = s + a.x + row * a.n;
    for (uint pos = simd; pos < length; pos += 4) {
        device const float* key = s + a.y + (first + pos) * a.stride + kv;
        float dot_product = 0.0f;
        for (uint i = lane; i < a.n; i += 32) dot_product += q[i] * key[i];
        float score = simd_sum(dot_product) / sqrt(float(a.n));
        if (lane == 0) scores[pos] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float score = tid < length ? scores[tid] : -INFINITY;
    float maximum = simd_max(score);
    if (lane == 0) max_parts[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = max(max(max_parts[0], max_parts[1]), max(max_parts[2], max_parts[3]));
    float probability = tid < length ? exp(score - maximum) : 0.0f;
    if (tid < length) scores[tid] = probability;
    float sum = simd_sum(probability);
    if (lane == 0) sum_parts[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        partial[0] = maximum;
        partial[1] = (sum_parts[0] + sum_parts[1]) + (sum_parts[2] + sum_parts[3]);
    }
    for (uint i = tid; i < a.n; i += 128) {
        float context = 0.0f;
        for (uint pos = 0; pos < length; ++pos)
            context += scores[pos] * s[a.scratch0 + (first + pos) * a.stride + kv + i];
        partial[2 + i] = context;
    }
}

kernel void attention_merge(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                            uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float max_parts[4], sum_parts[4], factors[128];
    uint stride = a.n + 2;
    device const float* partial = s + a.x + head * a.p * stride;
    float maximum = -INFINITY;
    for (uint tile = tid; tile < a.p; tile += 128) maximum = max(maximum, partial[tile * stride]);
    maximum = simd_max(maximum);
    if (lane == 0) max_parts[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = max(max(max_parts[0], max_parts[1]), max(max_parts[2], max_parts[3]));

    float sum = 0.0f, low = 0.0f, high = 0.0f;
    for (uint first = 0; first < a.p; first += 128) {
        uint length = min(128u, a.p - first);
        if (tid < length) {
            device const float* tile = partial + (first + tid) * stride;
            float factor = exp(tile[0] - maximum);
            factors[tid] = factor;
            sum += factor * tile[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < length; ++t) {
            device const float* tile = partial + (first + t) * stride + 2;
            if (tid < a.n) low += factors[t] * tile[tid];
            if (tid + 128 < a.n) high += factors[t] * tile[tid + 128];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    if (lane == 0) sum_parts[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = (sum_parts[0] + sum_parts[1]) + (sum_parts[2] + sum_parts[3]);
    device const float* gate = s + a.y + (a.tokens ? head : 2 * head + 1) * a.n;
    device float* output = s + a.out + head * a.n;
    if (tid < a.n) output[tid] = (low / sum) / (1.0f + exp(-gate[tid]));
    if (tid + 128 < a.n) output[tid + 128] = (high / sum) / (1.0f + exp(-gate[tid + 128]));
}

kernel void rope(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    uint half_dim = a.n / 2, j = i % half_dim;
    uint k = a.out + (i / half_dim) * a.stride + j;
    uint position_offset = a.p ? (i / (a.p * half_dim)) * half_dim : 0;
    float c = s[a.x + position_offset + j], t = s[a.y + position_offset + j];
    float left = s[k], right = s[k + half_dim];
    s[k] = left * c - right * t;
    s[k + half_dim] = right * c + left * t;
}

kernel void copy_values(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    uint channel = a.stride ? (i / a.n) * a.stride + (i % a.n) : i;
    s[a.out + i] = s[a.x + channel];
}

kernel void attention_scores(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    uint head = i / a.p, pos = i % a.p;
    device const float* q = s + a.x + head * a.n;
    device const float* k = s + a.y + pos * a.stride + (head / a.groups) * a.n;
    float sum = 0.0f;
    for (uint j = 0; j < a.n; ++j) sum += q[j] * k[j];
    s[a.out + i] = sum / sqrt(float(a.n));
}

kernel void softmax(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                    uint head [[thread_position_in_grid]]) {
    device float* scores = s + a.out + head * a.n;
    float maximum = scores[0], sum = 0.0f;
    for (uint i = 1; i < a.n; ++i) maximum = max(maximum, scores[i]);
    for (uint i = 0; i < a.n; ++i) {
        scores[i] = exp(scores[i] - maximum);
        sum += scores[i];
    }
    for (uint i = 0; i < a.n; ++i) scores[i] /= sum;
}

kernel void attention_context(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    uint head = i / a.n, channel = i % a.n;
    float sum = 0.0f;
    for (uint pos = 0; pos < a.p; ++pos)
        sum += s[a.x + head * a.p + pos] * s[a.y + pos * a.stride + (head / a.groups) * a.n + channel];
    s[a.out + i] = sum;
}

kernel void residual_add(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    s[a.out + i] += s[a.x + i];
}

kernel void swiglu(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    float gate = s[a.out + i];
    s[a.out + i] = (gate / (1.0f + exp(-gate))) * s[a.x + i];
}

kernel void sigmoid_gate(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    s[a.out + i] /= 1.0f + exp(-s[a.x + i]);
}

inline float conv_channel(device float* history, device const uchar* weights, uint width, float input) {
    for (uint j = 1; j < width; ++j) history[j - 1] = history[j];
    history[width - 1] = input;
    float sum = 0.0f;
    for (uint j = 0; j < width; ++j) sum += history[j] * unpack_fp32(weights, j);
    return gated_silu(sum);
}

kernel void delta_conv(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                       constant Args& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device float* history = s + a.y + i * a.n;
    device const uchar* weights = w + a.w + 4 * i * a.n;
    for (uint t = 0; t < max(1u, a.tokens); ++t) {
        uint slot = a.out + t * a.count + i;
        s[slot] = conv_channel(history, weights, a.n, s[slot]);
    }
}

kernel void delta_conv_norm(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                            constant Args& a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    bool normalize = row < a.groups;
    uint row_width = normalize ? a.p : a.stride;
    uint first = normalize ? row * a.p : a.groups * a.p + (row - a.groups) * a.stride;
    float sum = 0.0f;
    for (uint i = lane; i < row_width; i += width) {
        uint channel = first + i;
        float value = conv_channel(s + a.y + channel * a.n, w + a.w + 4 * channel * a.n,
                                   a.n, s[a.out + channel]);
        s[a.out + channel] = value;
        sum += value * value;
    }
    if (normalize) {
        float scale = 1.0f / sqrt(simd_sum(sum) + a.eps);
        for (uint i = lane; i < row_width; i += width) s[a.out + first + i] *= scale;
    }
}

kernel void delta_l2(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                     uint row [[thread_position_in_grid]]) {
    device float* head = s + a.out + (row / a.p) * a.stride + (row % a.p) * a.n;
    float sum = 0.0f;
    for (uint j = 0; j < a.n; ++j) sum += head[j] * head[j];
    float scale = 1.0f / sqrt(sum + a.eps);
    for (uint j = 0; j < a.n; ++j) head[j] *= scale;
}

kernel void delta_decay(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                         constant Args& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint head = i % a.p, offset = 2 * (i / a.p) * a.p + head;
    float z = s[a.x + i] + unpack_fp32(w + a.w, head);
    s[a.out + offset] = exp(-exp(unpack_fp32(w + a.aux, head)) * softplus_fp32(z));
    s[a.out + offset + a.p] = 1.0f / (1.0f + exp(-s[a.y + i]));
}

inline void recur_channel(device float* s, constant Args& a, uint i, float decay, float beta) {
    uint head = i / a.p;
    device const float* q = s + a.x + (head / a.groups) * a.n;
    device const float* k = q + a.stride;
    device float* state = s + a.aux + head * a.n * a.p + i % a.p;
    float estimate = 0.0f;
    for (uint j = 0; j < a.n; ++j) {
        state[j * a.p] *= decay;
        estimate += state[j * a.p] * k[j];
    }
    float value = s[a.x + 2 * a.stride + i];
    float correction = (value - estimate) * beta;
    float scale = 1.0f / sqrt(float(a.n)), result = 0.0f;
    for (uint j = 0; j < a.n; ++j) {
        state[j * a.p] += k[j] * correction;
        result += state[j * a.p] * (q[j] * scale);
    }
    s[a.out + i] = result;
}

kernel void delta_recur(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    uint head = i / a.p;
    recur_channel(s, a, i, s[a.y + head], s[a.y + head + a.count / a.p]);
}

kernel void delta_recur_gates(device float* s [[buffer(0)]], device const uchar* w [[buffer(1)]],
                              constant Args& a [[buffer(2)]], uint i [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint head = i / a.p;
    float decay = 0.0f, beta = 0.0f;
    if (lane == 0) {
        float z = s[a.y + head] + unpack_fp32(w + a.w, head);
        decay = exp(-exp(unpack_fp32(w + a.scratch1, head)) * softplus_fp32(z));
        beta = 1.0f / (1.0f + exp(-s[a.scratch0 + head]));
    }
    decay = simd_broadcast_first(decay);
    beta = simd_broadcast_first(beta);
    if (a.n != 128) {
        recur_channel(s, a, i, decay, beta);
        return;
    }
    // One output column per lane. Keep the decayed state local across both
    // reductions and preserve the FP32 accumulation order of recur_channel.
    device const float* q = s + a.x + (head / a.groups) * 128;
    device const float* k = q + a.stride;
    device float* state = s + a.aux + head * 128 * a.p + i % a.p;
    float column[128], estimate = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 128; ++j) {
        column[j] = state[j * a.p] * decay;
        estimate += column[j] * k[j];
    }
    float correction = (s[a.x + 2 * a.stride + i] - estimate) * beta;
    float scale = 1.0f / sqrt(float(a.n)), result = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 128; ++j) {
        float updated = column[j] + k[j] * correction;
        state[j * a.p] = updated;
        result += updated * (q[j] * scale);
    }
    s[a.out + i] = result;
}

// Four columns per SIMD group. Each column is split across eight lanes.
inline float delta_column_sum(float x) {
    x += simd_shuffle_xor(x, 16);
    x += simd_shuffle_xor(x, 8);
    return x + simd_shuffle_xor(x, 4);
}

kernel void delta_recur_block(device float* s [[buffer(0)]], constant Args& a [[buffer(2)]],
                               uint grid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint column = (grid / 32) * 4 + lane % 4;
    if (column >= a.count) return;
    uint head = column / a.p, first_key = lane / 4;
    uint heads = a.count / a.p, qkv_width = 2 * a.stride + a.count;
    device float* state = s + a.aux + head * 128 * a.p + column % a.p;
    float slice[16];
    #pragma unroll
    for (uint j = 0; j < 16; ++j) slice[j] = state[(first_key + 8 * j) * a.p];
    float scale = 1.0f / sqrt(128.0f);

    for (uint t = 0; t < a.tokens; ++t) {
        device const float* qkv = s + a.x + t * qkv_width;
        device const float* q = qkv + (head / a.groups) * 128;
        device const float* k = q + a.stride;
        device const float* gates = s + a.y + t * 2 * heads + head;
        float decay = gates[0], estimate = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            slice[j] *= decay;
            estimate += slice[j] * k[first_key + 8 * j];
        }
        float correction = (qkv[2 * a.stride + column] - delta_column_sum(estimate)) * gates[heads];
        float result = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            uint key = first_key + 8 * j;
            slice[j] += k[key] * correction;
            result += slice[j] * (q[key] * scale);
        }
        result = delta_column_sum(result);
        if (first_key == 0) s[a.out + t * a.count + column] = result;
    }
    #pragma unroll
    for (uint j = 0; j < 16; ++j) state[(first_key + 8 * j) * a.p] = slice[j];
}
