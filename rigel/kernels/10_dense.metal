// The big multiplications, and what sits right around them.
//
// Weights are packed in blocks of 64 outputs: [block][inputs / 8][8 tiles][8 inputs x 8 outputs]. One SIMD group handles a
// "piece": R x 8 tokens for C x 8 outputs. The best shape depends on how many tokens there are: every weight should be
// loaded as few times as possible, but there must be enough pieces to keep the whole GPU busy. When there are too few,
// the SIMD groups of a threadgroup split the inputs of one piece between them and add up their parts at the end.
//
// Almost every table comes after a normalisation, y = (scale * x / length of x) * table. The scale is worked into the
// table when it is packed (times FOLDED, to stay clear of the smallest 16-bit numbers), and the length is taken along
// the way, so the normalisation needs no step of its own.

constant float FOLDED = 64;

struct Dense {
  int inputs;   // input tiles (channels / 8)
  int outputs;  // output tiles per row in the result
  int lines;    // rows / 8
  float eps;    // of the normalisation
  int room;     // places per row in `tops`
};

constant bool D_SPLIT [[function_constant(0)]];   // the SIMD groups of a threadgroup divide the inputs of one piece
constant bool D_ADD [[function_constant(1)]];     // add the residual stream to the result
constant bool D_GLU [[function_constant(2)]];     // a block holds 32 gate and 32 value outputs; the result is silu(gate) * value
constant bool D_HEAD [[function_constant(3)]];    // the scores of the vocabulary: 32-bit, with penalties, and the best of each block (C = 8 only)
constant bool D_NORM [[function_constant(6)]];    // normalise the input
constant bool D_BODY = !D_HEAD;

template <int R, int C>
[[kernel]] void dense(device const half2* x [[buffer(0)]], device const half2* w [[buffer(1)]],
                      device half2* y [[buffer(2), function_constant(D_BODY)]], device const half2* residual [[buffer(3), function_constant(D_ADD)]],
                      device float2* scores [[buffer(4), function_constant(D_HEAD)]], device float* tops [[buffer(5), function_constant(D_HEAD)]],
                      device const Row* rows [[buffer(6), function_constant(D_HEAD)]], device const Choice* choices [[buffer(7), function_constant(D_HEAD)]],
                      device const uint* seen [[buffer(8), function_constant(D_HEAD)]], constant Dense& p [[buffer(9)]],
                      threadgroup float2* part [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  // Pieces are numbered through the tokens first, so that those next to each other use the same weights.
  const int piece = D_SPLIT ? group : group * sgs + sg, high = p.lines / R;
  const int row = piece % high * R, column = piece / high, block = column / (8 / C), third = column % (8 / C);
  const int wide = D_GLU ? C / 2 : C, first = column * wide;  // result tiles of this piece
  if (first >= p.outputs) return;
  const int from = D_SPLIT ? p.inputs * sg / sgs : 0, to = D_SPLIT ? p.inputs * (sg + 1) / sgs : p.inputs;
  const int step = p.inputs * 32;
  x += (row * p.inputs + from) * 32 + lane;
  w += (block * p.inputs + from) * 256 + third * wide * 32 + lane;

  mat sum[R][C];
  float length[R];
#pragma clang loop unroll(full)
  for (int i = 0; i < R * C; i++) sum[i / C][i % C] = mat(0);
#pragma clang loop unroll(full)
  for (int i = 0; i < R; i++) length[i] = 0;
  for (int k = from; k < to; k++, x += 32, w += 256) {
    mat a[R], b[C];
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++) {
      const float2 v = float2(x[i * step]);
      mine(a[i]) = v;
      if (D_NORM) length[i] += dot(v, v);
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < C; j++) mine(b[j]) = float2(w[(D_GLU ? j / wide * 4 + j % wide : j) * 32]);  // gates, then values
#pragma clang loop unroll(full)
    for (int i = 0; i < R * C; i++) simdgroup_multiply_accumulate(sum[i / C][i % C], a[i / C], b[i % C], sum[i / C][i % C]);
  }

  if (D_SPLIT) {
#pragma clang loop unroll(full)
    for (int i = 0; i < R * C; i++) part[(sg * R * C + i) * 32 + lane] = mine(sum[i / C][i % C]);
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++) part[(sgs * R * C + sg * R + i) * 32 + lane].x = length[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++) {
      length[i] = 0;
      for (int s = 0; s < sgs; s++) length[i] += part[(sgs * R * C + s * R + i) * 32 + lane].x;
    }
  }
  if (D_NORM)
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++) {  // the four threads of a row add up their parts
      length[i] += simd_shuffle_xor(length[i], 1);
      length[i] += simd_shuffle_xor(length[i], 8);
      length[i] = rsqrt(length[i] / (p.inputs * 8) + p.eps) / FOLDED;
    }

  if (D_HEAD) {
    const ushort2 at = spot(lane);
#pragma clang loop unroll(full)
    for (int r = 0; r < R; r++) {
      const int line = (row + r) * 8 + at.y, slot = rows[line].slot;
      const float penalty = slot < 0 ? 0.0f : choices[slot].penalty;
      const uint2 said = penalty == 0 ? 0 : ((device const uint2*)(seen + slot * p.outputs / 4))[block];
      float2 top = -1e30f;
#pragma clang loop unroll(full)
      for (int j = 0; j < C; j++) {
        const uint bits = said[j / 4] >> ((j % 4) * 8 + at.x);
        const float2 v = mine(sum[r][j]) * (D_NORM ? length[r] : 1.0f) - penalty * float2(bits & 1, bits >> 1 & 1);
        scores[((row + r) * p.outputs + first + j) * 32 + lane] = v;
        top = max(top, v);
      }
      float best = max(top.x, top.y);
      best = max(best, simd_shuffle_xor(best, 1));
      best = max(best, simd_shuffle_xor(best, 8));
      if (at.x == 0) tops[line * p.room + block] = best;
    }
    return;
  }

  // Without a split every SIMD group writes its own piece; with one, they share the work of adding up the parts.
  for (int i = D_SPLIT ? sg : 0; i < R * wide; i += D_SPLIT ? sgs : 1) {
    const int r = i / wide, j = i % wide;
    float2 v = 0, u = 0;
    if (D_SPLIT) {
      for (int s = 0; s < sgs; s++) {
        v += part[((s * R + r) * C + j) * 32 + lane];
        if (D_GLU) u += part[((s * R + r) * C + j + wide) * 32 + lane];
      }
    } else {
      v = mine(sum[r][j]);
      if (D_GLU) u = mine(sum[r][(j + wide) % C]);
    }
    if (D_NORM) v *= length[r], u *= length[r];
    if (D_GLU) v = silu(v) * u;
    const int out = ((row + r) * p.outputs + first + j) * 32 + lane;
    if (D_ADD) v += float2(residual[out]);
    y[out] = half2(v);
  }
}
#define DENSE(R, C) template [[host_name("dense_" #R #C)]] [[kernel]] void dense<R, C>(device const half2*, device const half2*, device half2*, device const half2*, device float2*, device float*, device const Row*, device const Choice*, device const uint*, constant Dense&, threadgroup float2*, uint, ushort, ushort, ushort);
DENSE(1, 8) DENSE(2, 8) DENSE(2, 4) DENSE(4, 4)

// ---------- Weights from a model file into the packed layout ----------

struct Pack {
  int first;   // where the table starts in the bound memory, in values
  int inputs, outputs;
  int at;      // output number in the packed table that gets the table's first output
  int spread;  // 0: one after the other. 1 or 2: the gate or value half of blocks of 32 + 32
};
constant int P_TYPE [[function_constant(4)]];    // 0 bfloat16, 1 float16, 2 float32
constant bool P_FOLD [[function_constant(14)]];  // work in the scale of the normalisation before this table

[[kernel]] void pack(device const ushort* in [[buffer(0)]], device half* w [[buffer(1)]], device const float* scale [[buffer(2)]],
                     device atomic_uint* bad [[buffer(3)]], constant Pack& p [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
  const uint k = id.x, o = id.y;
  const ulong i = ulong(o) * p.inputs + k;
  float v = P_TYPE == 0 ? bf16(in[p.first + i]) : P_TYPE == 1 ? float(as_type<half>(in[p.first + i]))
                                                       : as_type<float>(uint(in[p.first + 2 * i]) | uint(in[p.first + 2 * i + 1]) << 16);
  if (P_FOLD) v *= scale[k] * FOLDED;
  if ((as_type<uint>(v) & 0x7fffffff) >= 0x477ff000) atomic_store_explicit(bad, 1, memory_order_relaxed);  // 65520 or more: no 16-bit number
  const uint to = p.spread ? (o / 32) * 64 + (p.spread - 1) * 32 + o % 32 : o + p.at;
  w[(ulong(to / 64) * (p.inputs / 8) + k / 8) * 512 + (to % 64 / 8) * 64 + cell(k % 8, to % 8)] = half(v);
}

// ---------- Token lookup ----------

struct Embed {
  int rows, inputs;  // tokens in this pass; channels / 8
  int length;        // places per text in `texts`
};

// The table is packed like all others, with a scale worked in that is divided out here.
[[kernel]] void embed(device const half* table [[buffer(0)]], device const int* texts [[buffer(1)]], device const Row* rows [[buffer(2)]],
                      device half2* y [[buffer(3)]], device const float* scale [[buffer(4)]], constant Embed& p [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  const ushort2 at = spot(lane);
  const int row = group.y * 8 + at.y;
  half2 v = 0;
  if (row < p.rows && rows[row].slot >= 0) {
    const uint token = max(texts[rows[row].slot * p.length + rows[row].position], 0);  // below 0: the step before this one has failed, which the CPU will see
    device const half* tile = table + (ulong(token / 64) * p.inputs + group.x) * 512 + (token % 64 / 8) * 64;
    const float2 folded = float2(scale[group.x * 8 + at.x], scale[group.x * 8 + at.x + 1]) * FOLDED;
    v = half2(float2(tile[cell(at.x, token % 8)], tile[cell(at.x + 1, token % 8)]) / folded);
  }
  y[(group.y * p.inputs + group.x) * 32 + lane] = v;
}

// ---------- Copying single rows out of a tiled array ----------

[[kernel]] void pick(device const half* x [[buffer(0)]], device const int* which [[buffer(1)]], device half* y [[buffer(2)]], constant int& tiles [[buffer(3)]],
                     uint2 id [[thread_position_in_grid]]) {
  y[tiled(id.y, id.x, tiles)] = which[id.y] < 0 ? 0.0h : x[tiled(which[id.y], id.x, tiles)];
}
