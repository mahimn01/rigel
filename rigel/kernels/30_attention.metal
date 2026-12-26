// The attention layers.
//
// Keys and values live in pages of 256 tokens. A table says which pages a text uses, so texts with the same beginning
// can share pages. Four query heads always share one key/value head.
//   keys    [page][key head][token / 8][channel / 8], tiles with rows = token, columns = channel
//   values  [page][key head][token / 8][channel / 8], tiles with rows = channel, columns = token
// so that 4 neighbours of what gets added up are always next to each other.
//
// The history can be stored in 16 bits, or in 8 bits with a scale for every 16 channels of a token. The 8-bit form needs
// 9/16 of the memory and of the memory traffic, which is what limits the speed when texts get long.
//
// Writing (one new token per text):  attention_keep, attention_match, attention_read, attention_merge
// Reading (many tokens per text):    attention_keep, attention_scan
// Writing with guesses:              all of them; a text that fills 8 rows goes through its history only once, with attention_scan

struct Attention {
  int heads;     // query heads
  int inputs;    // tiles per row of the projected input: query (and gate) of each head | keys | values
  int pages;     // places per text in the page table
  int history;   // pages per text that the scratch memory has room for
  float scale, eps;
};

constant int A_DIM [[function_constant(10)]];    // channels per head
constant int A_TURN [[function_constant(11)]];   // channels per head that carry the position (rotary embedding)
constant bool A_NORM [[function_constant(12)]];  // queries and keys are normalised
constant bool A_GATE [[function_constant(13)]];  // each query comes with a gate for the answer

constant bool A_SMALL [[function_constant(15)]]; // the history is stored in 8 bits
constant bool A_MIXED [[function_constant(16)]]; // writing with guesses

// Do this row and its 7 neighbours belong to one text? Then attention_scan takes care of them.
inline bool together(device const Row* rows, uint row) { return rows[row & ~7u].slot >= 0 && rows[row & ~7u].slot == rows[row | 7u].slot; }

constant int PAGE = 256;
constant int BLOCK = PAGE * A_DIM * (A_SMALL ? 9 : 16) / 8;  // bytes of one page for one key head: values, then scales

// Neighbouring values of a block, by the number of the first one. 8-bit values come out between -1 and 1.
inline float4 four(device const uchar* block, uint at) {
  if (A_SMALL) return float4(half4(((device const rgba8snorm<half4>*)block)[at / 4]));
  return float4(((device const half4*)block)[at / 4]);
}
inline float2 two(device const uchar* block, uint at) {
  if (A_SMALL) return float2(half2(((device const rg8snorm<half2>*)block)[at / 2]));
  return float2(((device const half2*)block)[at / 2]);
}
// The scales of a block: [16 channels][token].
inline device half* scales(device uchar* block) { return (device half*)(block + PAGE * A_DIM); }
inline device const half* scales(device const uchar* block) { return (device const half*)(block + PAGE * A_DIM); }
constant float NEVER = -1e30f;

// Adds up what groups of neighbouring threads (8, or 16 if `sixteen`) each have for 8 things. Afterwards thread s of a group
// holds the sum for thing s % 8. In every round a thread gives away the half that is not its own.
inline float4 gather(thread float4 (&v)[8], ushort lane, bool sixteen) {
  if (sixteen)
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) v[i] += simd_shuffle_xor(v[i], 8);
  const bool a = lane & 4, b = lane & 2, c = lane & 1;
  float4 u[4], w[2];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) u[i] = select(v[i], v[i + 4], a) + simd_shuffle_xor(select(v[i + 4], v[i], a), 4);
#pragma clang loop unroll(full)
  for (int i = 0; i < 2; i++) w[i] = select(u[i], u[i + 2], b) + simd_shuffle_xor(select(u[i + 2], u[i], b), 2);
  return select(w[0], w[1], c) + simd_shuffle_xor(select(w[1], w[0], c), 1);
}

// Rotates channel `c`: `v` is its value, `other` that of its partner half the rotary width away. angles = (cos, sin).
inline float4 turned(float4 v, float4 other, int c, device const float2* angles) {
  const int half_width = A_TURN / 2, i = c % half_width;
  const float4 cosine = float4(angles[i].x, angles[i + 1].x, angles[i + 2].x, angles[i + 3].x);
  const float4 sine = float4(angles[i].y, angles[i + 1].y, angles[i + 2].y, angles[i + 3].y);
  return v * cosine + (c < half_width ? -other : other) * sine;
}

// Files keys and values of every row under its text and position. One SIMD group per row and key head. If the network has
// failed for a token (a number too large for 16 bits), zeros are filed: the history must stay clean, because the next text
// that gets this place cannot tell what is left over from this one. `failed` keeps the first such position of each text.
[[kernel]] void attention_keep(device const half* x [[buffer(0)]], device const Row* rows [[buffer(1)]], device const int* table [[buffer(2)]],
                               device const float2* angles [[buffer(3)]], device const float* scale [[buffer(4)]], device uchar* keys [[buffer(5)]],
                               device uchar* values [[buffer(6)]], device atomic_int* failed [[buffer(7)]], constant Attention& p [[buffer(8)]],
                               uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const Row me = rows[group.x];
  if (me.slot < 0) return;
  const int kv = group.y, kvs = p.heads / 4, each = A_DIM / 32;  // channels per thread
  const int page = table[me.slot * p.pages + me.position / PAGE], h = me.position % PAGE;
  const int from = p.heads * A_DIM * (A_GATE ? 2 : 1) + kv * A_DIM + lane * each;
  const int at = (h / 8) * A_DIM * 8;
  keys += ulong(page * kvs + kv) * BLOCK;
  values += ulong(page * kvs + kv) * BLOCK;

  float4 k[2], v[2];
  float square = 0;
  for (int n = 0; n < each / 4; n++) {
    k[n] = float4(((device const half4*)x)[tiled(group.x, from + n * 4, p.inputs) / 4]);
    square += dot(k[n], k[n]);
  }
  const float unit = A_NORM ? rsqrt(simd_sum(square) / A_DIM + p.eps) : 1.0f;
  for (int n = 0; n < each / 4; n++) {
    const int c = lane * each + n * 4;
    if (A_NORM) k[n] *= unit * ((device const float4*)scale)[c / 4];
    const float4 other = simd_shuffle_xor(k[n], A_TURN / 2 / each);
    if (c < A_TURN) k[n] = turned(k[n], other, c, angles + me.position * (A_TURN / 2));
    v[n] = float4(((device const half4*)x)[tiled(group.x, from + kvs * A_DIM + n * 4, p.inputs) / 4]);
  }
  bool4 bad = false;  // looks at the bits, because the compiler assumes that all numbers are finite; 0x477ff000 is 65520
  for (int n = 0; n < each / 4; n++) bad |= (as_type<uint4>(k[n]) & 0x7fffffff) >= 0x477ff000 || (as_type<uint4>(v[n]) & 0x7fffffff) >= 0x477ff000;
  if (simd_any(any(bad))) {
    for (int n = 0; n < each / 4; n++) k[n] = v[n] = 0;
    if (lane == 0) atomic_fetch_min_explicit(&failed[me.slot], me.position, memory_order_relaxed);
  }
  if (A_SMALL) {  // the largest of 16 channels, which are in 2 or 4 threads, is the scale
    float2 top = 0;
    for (int n = 0; n < each / 4; n++) {
      const float4 a = abs(k[n]), b = abs(v[n]);
      top = max(top, float2(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w))));
    }
    top = max(top, simd_shuffle_xor(top, 1));
    if (each == 4) top = max(top, simd_shuffle_xor(top, 2));
    top = float2(half2(min(max(top, 1e-6f) * 1.001f, 65504.0f)));  // rounding must not make it smaller than the largest value
    if (lane * each % 16 == 0) {
      const int part = lane * each / 16;
      scales(keys)[part * PAGE + h] = half(top.x);
      scales(values)[part * PAGE + h] = half(top.y);
    }
    for (int n = 0; n < each / 4; n++) k[n] /= top.x, v[n] /= top.y;
  }
  for (int n = 0; n < each / 4; n++) {
    const int c = lane * each + n * 4, tile = at + (c / 8) * 64;
    if (A_SMALL) ((device rgba8snorm<half4>*)keys)[(tile + cell(h % 8, c % 8)) / 4] = half4(k[n]);
    else ((device half4*)keys)[(tile + cell(h % 8, c % 8)) / 4] = half4(k[n]);
    for (int i = 0; i < 4; i++) {
      if (A_SMALL) ((device r8snorm<half>*)values)[tile + cell((c + i) % 8, h % 8)] = half(v[n][i]);
      else ((device half*)values)[tile + cell((c + i) % 8, h % 8)] = half(v[n][i]);
    }
  }
}

// ---------- Writing: one query per text ----------

// How well a page's 256 tokens match the query, for 4 heads. 256 threads: each compares 8 tokens on an eighth (or a
// sixteenth) of the channels; at the end each has the scores of one token.
[[kernel]] void attention_match(device const half4* x [[buffer(0)]], device const Row* rows [[buffer(1)]], device const int* table [[buffer(2)]],
                                device const float2* angles [[buffer(3)]], device const float4* scale [[buffer(4)]], device const uchar* keys [[buffer(5)]],
                                device float* scores [[buffer(6)]], device float4* peaks [[buffer(7)]], constant Attention& p [[buffer(8)]],
                                threadgroup float4* shared [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
                                ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  const Row me = rows[group.x];
  const int kv = group.y, page = group.z, kvs = p.heads / 4, fours = A_DIM / 4;
  if (me.slot < 0 || page > me.position / PAGE || (A_MIXED && together(rows, group.x))) return;
  threadgroup float4* q = shared;                                 // [4 heads][channels / 4]
  threadgroup float* part = (threadgroup float*)(shared + 256);   // [8 SIMD groups]
  threadgroup float4* tops = shared + 258;                        // [8 SIMD groups]

  // The 4 queries: normalised and turned to their position.
  const int head = id / fours, c = (id % fours) * 4;
  float4 mine = 0;
  if (head < 4) mine = float4(x[tiled(group.x, (kv * 4 + head) * A_DIM * (A_GATE ? 2 : 1) + c, p.inputs) / 4]);
  const float square = simd_sum(dot(mine, mine));
  if (lane == 0) part[sg] = square;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (A_NORM) {
    float whole = 0;
    for (int s = 0; s < fours / 32; s++) whole += part[(sg / (fours / 32)) * (fours / 32) + s];
    mine *= rsqrt(whole / A_DIM + p.eps) * scale[c / 4];
  }
  const float4 other = simd_shuffle_xor(mine, A_TURN / 8);
  if (c < A_TURN) mine = turned(mine, other, c, angles + me.position * (A_TURN / 2));
  if (head < 4) q[id] = mine;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  keys += ulong(table[me.slot * p.pages + page] * kvs + kv) * BLOCK;
  const int tile = id / 8, own = fours / 8, from = (id % 8) * own;  // own: groups of 4 channels
  float4 sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (page * PAGE + tile * 8 <= me.position)
    for (int n = from; n < from + own; n++) {
      const float4 a = q[n], b = q[fours + n], c = q[2 * fours + n], d = q[3 * fours + n];
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; i++) {
        float4 k = four(keys, tile * A_DIM * 8 + (n / 2) * 64 + cell(i, (n & 1) * 4));
        if (A_SMALL) k *= scales(keys)[(n / 4) * PAGE + tile * 8 + i];
        sums[i] += float4(dot(k, a), dot(k, b), dot(k, c), dot(k, d));
      }
    }
  float4 score = gather(sums, lane, false);
  const bool seen = page * PAGE + id <= me.position;
  score = seen ? score * p.scale : NEVER;
  scores += ((group.x * kvs + kv) * 4 * p.history) * PAGE + page * PAGE + id;
  for (int a = 0; a < 4; a++) scores[a * p.history * PAGE] = score[a];
  const float4 top = simd_max(score);
  if (lane == 0) tops[sg] = top;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (id == 0) {
    float4 peak = tops[0];
    for (int s = 1; s < 8; s++) peak = max(peak, tops[s]);
    peaks[(group.x * kvs + kv) * p.history + page] = peak;
  }
}

// Adds up a page's values by their weights, for 4 heads. 256 threads: each works on 8 channels, for an eighth (or a
// sixteenth) of the tokens.
[[kernel]] void attention_read(device const Row* rows [[buffer(0)]], device const int* table [[buffer(1)]], device const uchar* values [[buffer(2)]],
                               device const float4* scores [[buffer(3)]], device const float4* peaks [[buffer(4)]], device float4* parts [[buffer(5)]],
                               device float4* totals [[buffer(6)]], constant Attention& p [[buffer(7)]], threadgroup float4* shared [[threadgroup(0)]],
                               uint3 group [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const Row me = rows[group.x];
  const int kv = group.y, page = group.z, kvs = p.heads / 4;
  if (me.slot < 0 || page > me.position / PAGE || (A_MIXED && together(rows, group.x))) return;
  threadgroup float4* w = shared;                          // [4 heads][tokens / 4]
  threadgroup float* part = (threadgroup float*)(shared + 256);  // [8 SIMD groups]
  const int own = (group.x * kvs + kv) * p.history;
  float4 peak = peaks[own];
  for (int n = 1; n <= me.position / PAGE; n++) peak = max(peak, peaks[own + n]);

  {
    const int head = id / 64;
    const float4 weight = exp(scores[(own * 4 + head * p.history + page) * 64 + id % 64] - peak[head]);
    w[id] = weight;
    const float total = simd_sum(dot(weight, 1.0f));  // two SIMD groups per head
    if (lane == 0) part[sg] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (id == 0) totals[own + page] = float4(part[0] + part[1], part[2] + part[3], part[4] + part[5], part[6] + part[7]);

  values += ulong(table[me.slot * p.pages + page] * kvs + kv) * BLOCK;
  const int parts_of = 2048 / A_DIM, tile = id / parts_of, many = 64 / parts_of, from = (id % parts_of) * many;  // in groups of 4 tokens
  device const half4* scale = (device const half4*)(scales(values) + (tile / 2) * PAGE);
  float4 sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int n = from; n < from + many && page * PAGE + n * 4 <= me.position; n++) {
    float4 a = w[n], b = w[64 + n], c = w[128 + n], d = w[192 + n];
    if (A_SMALL) {
      const float4 unit = float4(scale[n]);
      a *= unit, b *= unit, c *= unit, d *= unit;
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) {
      const float4 v = four(values, (n / 2) * A_DIM * 8 + tile * 64 + cell(i, (n & 1) * 4));
      sums[i] += float4(dot(v, a), dot(v, b), dot(v, c), dot(v, d));
    }
  }
  const float4 out = gather(sums, lane, parts_of == 16);
  if (id % parts_of < 8) parts[(own + page) * A_DIM + tile * 8 + id % parts_of] = out;
}

// Joins the pages, and applies the gate. One thread per text, key head and channel.
[[kernel]] void attention_merge(device const half* x [[buffer(0)]], device const Row* rows [[buffer(1)]], device const float4* parts [[buffer(2)]],
                                device const float4* totals [[buffer(3)]], device half* y [[buffer(4)]], constant Attention& p [[buffer(5)]],
                                uint3 id [[thread_position_in_grid]]) {
  const Row me = rows[id.x];
  if (me.slot < 0 || (A_MIXED && together(rows, id.x))) return;
  const int own = (id.x * (p.heads / 4) + id.y) * p.history;
  float4 sum = 0, total = 0;
  for (int n = 0; n <= me.position / PAGE; n++) {
    sum += parts[(own + n) * A_DIM + id.z];
    total += totals[own + n];
  }
  sum /= total;
  for (int a = 0; a < 4; a++) {
    const int head = id.y * 4 + a;
    if (A_GATE) sum[a] /= 1.0f + exp(-float(x[tiled(id.x, (head * 2 + 1) * A_DIM + id.z, p.inputs)]));
    y[tiled(id.x, head * A_DIM + id.z, p.heads * A_DIM / 8)] = half(sum[a]);
  }
}

// ---------- Reading: many queries per text ----------

// 8 neighbouring tokens of a text, 4 heads. 16 SIMD groups. They go through the history in blocks of 128 tokens: first
// each SIMD group matches 8 of the tokens, then each adds up its share of the channels.
[[kernel, max_total_threads_per_threadgroup(512)]] void attention_scan(
    device const half2* x [[buffer(0)]], device const Row* rows [[buffer(1)]], device const int* table [[buffer(2)]],
    device const float2* angles [[buffer(3)]], device const float* scale [[buffer(4)]], device const uchar* keys [[buffer(5)]],
    device const uchar* values [[buffer(6)]], device half* y [[buffer(7)]], constant Attention& p [[buffer(8)]],
    threadgroup half2* shared [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const Row me = rows[group.x * 8];
  if (me.slot < 0 || (A_MIXED && !together(rows, group.x * 8))) return;
  int last = me.position;  // the last token of the text in these rows
  for (int n = 1; n < 8; n++)
    if (rows[group.x * 8 + n].slot == me.slot) last = max(last, rows[group.x * 8 + n].position);
  const int kv = group.y, kvs = p.heads / 4, tiles = A_DIM / 8;
  const ushort2 at = spot(lane);
  const ushort r = at.y, c = at.x;
  threadgroup half2* q = shared;             // [4 heads][tiles][32], rows = channel, columns = query
  threadgroup half2* w = shared + 4096;      // [4 heads][16 history tiles][32], rows = history token, columns = query
  threadgroup float* few = (threadgroup float*)(shared + 6144);  // [4 heads][8 queries][16 SIMD groups]

  // The queries: normalised and turned to their position.
  {
    const int head = sg / 4, own = tiles / 4, from = (sg % 4) * own;
    device const half2* line = x + (group.x * p.inputs + (kv * 4 + head) * tiles * (A_GATE ? 2 : 1)) * 32 + lane;
    float square = 0;
    for (int n = from; n < from + own; n++) {
      const float2 v = float2(line[n * 32]);
      square += dot(v, v);
    }
    square += simd_shuffle_xor(square, 1);
    square += simd_shuffle_xor(square, 8);
    if (c == 0) few[(head * 8 + r) * 4 + sg % 4] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float unit = A_NORM ? rsqrt(dot(((threadgroup float4*)few)[head * 8 + r], float4(1)) / A_DIM + p.eps) : 1.0f;
    const int half_width = A_TURN / 2;
    device const float2* angle = angles + (me.position + r) * half_width;
    for (int n = from; n < from + own; n++) {
      const int channel = n * 8 + c;
      float2 v = float2(line[n * 32]) * unit;
      if (A_NORM) v *= float2(scale[channel], scale[channel + 1]);
      if (channel < A_TURN) {
        const bool low = channel < half_width;
        const int partner = low ? channel + half_width : channel - half_width, i = channel % half_width;
        float2 other = float2(line[(partner / 8) * 32]) * unit;
        if (A_NORM) other *= float2(scale[partner], scale[partner + 1]);
        v = v * float2(angle[i].x, angle[i + 1].x) + (low ? -other : other) * float2(angle[i].y, angle[i + 1].y);
      }
      threadgroup half* tile = (threadgroup half*)(q + (head * tiles + n) * 32);
      tile[cell(c, r)] = half(v.x);
      tile[cell(c + 1, r)] = half(v.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int wide = tiles / 16;  // channel tiles per SIMD group when adding up: 2, or 1 for 128 channels
  mat out[8];
  float2 peak[4], total[4];
#pragma clang loop unroll(full)
  for (int a = 0; a < 4; a++) {
    out[a] = out[a + 4] = mat(0);
    peak[a] = NEVER;
    total[a] = 0;
  }
  for (int block = 0; block <= last / 128; block++) {
    const ulong page = ulong(table[me.slot * p.pages + block / 2] * kvs + kv) * BLOCK;
    const int inside = (block & 1) * 128;  // tokens of the page before this block
    device const uchar* key = keys + page;
    device const uchar* value = values + page;
    const int h = block * 128 + sg * 8;  // this SIMD group's 8 tokens of the history

    // Matches. Rows = history token, columns = query.
    float2 score[4] = {NEVER, NEVER, NEVER, NEVER};
    if (h <= last) {
      mat s[4] = {mat(0), mat(0), mat(0), mat(0)}, k, part;
      const int mine_at = (inside + sg * 8) * A_DIM + lane * 2;
      float unit = 1;
      for (int n = 0; n < tiles; n++) {
        if (A_SMALL && n % 2 == 0) unit = scales(key)[(n / 2) * PAGE + inside + sg * 8 + r];
        mine(k) = two(key, mine_at + n * 64) * unit;
#pragma clang loop unroll(full)
        for (int a = 0; a < 4; a++) {
          mine(part) = float2(q[(a * tiles + n) * 32 + lane]);
          simdgroup_multiply_accumulate(s[a], k, part, s[a]);
        }
      }
      const bool2 seen = bool2(h + r <= me.position + c, h + r <= me.position + c + 1) && h + r <= last;
#pragma clang loop unroll(full)
      for (int a = 0; a < 4; a++) score[a] = select(float2(NEVER), mine(s[a]) * p.scale, seen);
    }
#pragma clang loop unroll(full)
    for (int a = 0; a < 4; a++) {
      float2 top = max(score[a], simd_shuffle_xor(score[a], 2));
      top = max(top, simd_shuffle_xor(top, 4));
      top = max(top, simd_shuffle_xor(top, 16));
      if (r == 0) {
        few[(a * 8 + c) * 16 + sg] = top.x;
        few[(a * 8 + c + 1) * 16 + sg] = top.y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weights relative to the best match so far. If that changes, what was added up before counts for less.
#pragma clang loop unroll(full)
    for (int a = 0; a < 4; a++) {
      float2 top;
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; e++) {
        threadgroup const float4* t = (threadgroup const float4*)few + (a * 8 + c + e) * 4;
        const float4 m = max(max(t[0], t[1]), max(t[2], t[3]));
        top[e] = max(max(m.x, m.y), max(m.z, m.w));
      }
      top = max(top, peak[a]);
      const float2 less = exp(peak[a] - top), weight = exp(score[a] - top);
      peak[a] = top;
      total[a] = total[a] * less + weight;
      mine(out[a]) *= less;
      mine(out[a + 4]) *= less;
      w[(a * 16 + sg) * 32 + lane] = half2(weight);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Values. Rows = channel, columns = query.
    const int value_at = inside * A_DIM + sg * wide * 64 + lane * 2;
    for (int n = 0; n < 16 && block * 128 + n * 8 <= last; n++) {
      mat v, v2, part;
      float2 unit = 1;  // of the 16 channels that this SIMD group (or two of them) works on
      if (A_SMALL) unit = float2(((device const half2*)(scales(value) + (sg * wide / 2) * PAGE + inside + n * 8 + c))[0]);
      mine(v) = two(value, value_at + n * tiles * 64) * unit;
      if (wide == 2) mine(v2) = two(value, value_at + (n * tiles + 1) * 64) * unit;
#pragma clang loop unroll(full)
      for (int a = 0; a < 4; a++) {
        mine(part) = float2(w[(a * 16 + n) * 32 + lane]);
        simdgroup_multiply_accumulate(out[a], v, part, out[a]);
        if (wide == 2) simdgroup_multiply_accumulate(out[a + 4], v2, part, out[a + 4]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma clang loop unroll(full)
  for (int a = 0; a < 4; a++) {
    float2 sum = total[a] + simd_shuffle_xor(total[a], 2);
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 16);
    if (r == 0) {
      few[(a * 8 + c) * 16 + sg] = sum.x;
      few[(a * 8 + c + 1) * 16 + sg] = sum.y;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int a = 0; a < 4; a++) {
    float2 sum;
    for (int e = 0; e < 2; e++) {
      threadgroup const float4* t = (threadgroup const float4*)few + (a * 8 + c + e) * 4;
      sum[e] = dot(t[0] + t[1] + t[2] + t[3], float4(1));
    }
#pragma clang loop unroll(full)
    for (int e = 0; e < wide; e++) {
      const int head = kv * 4 + a, tile = sg * wide + e;
      float2 v = mine(out[a + e * 4]) / sum;
      if (A_GATE) {
        device const half* gate = (device const half*)(x + (group.x * p.inputs + (head * 2 + 1) * tiles + tile) * 32);
        v /= 1.0f + exp(-float2(gate[cell(c, r)], gate[cell(c + 1, r)]));
      }
      device half* to = y + (group.x * p.heads * tiles + head * tiles + tile) * 64;
      to[cell(c, r)] = half(v.x);
      to[cell(c + 1, r)] = half(v.y);
    }
  }
}
