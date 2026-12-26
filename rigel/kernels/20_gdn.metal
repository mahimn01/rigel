// The recurrent layers of Qwen3.5 ("gated delta net").
//
// Each head keeps a 128 x 128 table S. For every token:
//   S = g S;  u = beta (v - S'k);  S = S + k u';  answer = S'q        (' = transposed)
// q, k and v come out of a short convolution over the last 4 tokens.
//
// Writing, the time goes into moving S. So gdn_step only reads it: the last few updates wait as pairs (k, u) and are worked
// into S every FOLD tokens, a different head each time. gdn_scan reads long texts: 8 tokens at a time, with S in the
// registers of 16 SIMD groups, 8 columns each.
//
// S is stored in 32 or 16 bits, as 8x8 tiles [k / 8][v / 8] whose rows are v and whose columns are k, so 4 values along k are neighbours.

struct Gdn {
  int key_heads, value_heads;
  int inputs;  // tiles per row of the projected input: query | key | value | z | beta | alpha
  int phase;   // moves the folding, so that the layers take turns
  float eps;
};

constant int FOLD = 8;   // how many tokens a table waits for its updates
constant int RING = 16;  // places for updates, and for the last inputs of the convolution: token number % RING
constant int G_MOST [[function_constant(8)]];  // most tokens of one text per step: 1 to 8
constant bool G_SMALL [[function_constant(17)]];  // S is stored in 16 bits

// The updates that wait for one head: those of tokens first..position-1.
struct Waiting {
  int first;
  bool fold;   // it is time to work them into the table
  bool empty;  // the stored table is from an earlier text and counts as zero
};
// folded: the table holds the text's first so many tokens. That is only up to date once something has been written.
inline Waiting waiting(int position, int base, int folded, int turn) {
  Waiting w;
  w.first = position == base ? base : folded;
  w.fold = (position + turn) / FOLD != (w.first + turn) / FOLD;
  w.empty = w.first == 0;
  return w;
}

// Item i of the stored tables. Small: half or half4.
template <typename Small, typename Full> inline Full stored(device Full* state, int i) { return G_SMALL ? Full(((device Small*)state)[i]) : state[i]; }
template <typename Small, typename Full> inline void store(device Full* state, int i, Full value) {
  if (G_SMALL) ((device Small*)state)[i] = Small(value);
  else state[i] = value;
}

inline float softplus(float x) { return max(x, 0.0f) + log(1.0f + exp(-abs(x))); }
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// The next token of a text, and perhaps some guessed ones after it, for one head. 128 threads, one per value channel.
// All of them share one pass over the table. If a guess turns out wrong, nothing has to be undone: only updates of tokens
// that are certain are ever worked into the table, and the places of the others are simply used again.
[[kernel]] void gdn_step(device const half* x [[buffer(0)]], device const Segment* texts [[buffer(1)]], device const float4* conv [[buffer(2)]],
                         device const float2* decay [[buffer(3)]], device const float* scale [[buffer(4)]], device half* past [[buffer(5)]],
                         device float4* state [[buffer(6)]], device float* pairs [[buffer(7)]], device float* fades [[buffer(8)]],
                         device int* folded [[buffer(9)]], device half* y [[buffer(10)]], constant Gdn& p [[buffer(11)]],
                         threadgroup float* shared [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                         ushort j [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const Segment text = texts[group.x];
  if (text.count <= 0) return;
  const int head = group.y, key_head = head * p.key_heads / p.value_heads, count = G_MOST == 1 ? 1 : text.count;
  const int channels = (2 * p.key_heads + p.value_heads) * 128, own = text.slot * p.value_heads + head;
  pairs += own * RING * 256;
  fades += own * RING;
  threadgroup float* ks = shared;                  // [tokens][128]
  threadgroup float* qs = shared + G_MOST * 128;   // [tokens][128]
  threadgroup float3* sums = (threadgroup float3*)(shared + G_MOST * 256);          // [tokens][4 SIMD groups]
  threadgroup float2* waits = (threadgroup float2*)(shared + G_MOST * 272);         // [tokens][4][RING]
  threadgroup float* squares = shared + G_MOST * 400;                               // [tokens][4], apart from `sums`: slower threads may still be reading those
  threadgroup float2* links = (threadgroup float2*)(shared + G_MOST * 404);         // [tokens][earlier tokens][4]

  // The convolution over each token and the three before it, then SiLU.
  float qs_own[8], ks_own[8], vs_own[8];
  device half* ring = past + text.slot * RING * channels;
  for (int t = 0; t < count; t++) {
    float qkv[3];
    for (int n = 0; n < 3; n++) {
      const int c = (n == 2 ? 2 * p.key_heads + head : n * p.key_heads + key_head) * 128 + j, place = text.position + t;
      float4 last = 0;
      last.w = x[tiled(text.row + t, c, p.inputs)];
      for (int back = 1; back < 4 && back <= place; back++)
        last[3 - back] = back <= t ? x[tiled(text.row + t - back, c, p.inputs)] : ring[((place - back) % RING) * channels + c];
      if (n == 2 || head * p.key_heads % p.value_heads == 0) ring[(place % RING) * channels + c] = half(last.w);  // two heads may share q and k
      qkv[n] = silu(dot(last, conv[c]));
    }
    qs_own[t] = qkv[0], ks_own[t] = qkv[1], vs_own[t] = qkv[2];
  }

  // Lengths of q and k, and how both relate to the waiting updates and to the tokens before them in this step.
  const Waiting w = waiting(text.position, text.base, folded[own], head + p.phase);
  for (int t = 0; t < count; t++) {
    const float q = qs_own[t], k = ks_own[t];
    ks[t * 128 + j] = k;
    qs[t * 128 + j] = q;
    const float3 part = simd_sum(float3(k * k, q * q, k * q));
    if (lane == 0) sums[t * 4 + sg] = part;
    if (!w.fold)
      for (int m = w.first; m < text.position; m++) {
        const float2 with = simd_sum(pairs[(m % RING) * 256 + j] * float2(k, q));
        if (lane == 0) waits[(t * 4 + sg) * RING + m % RING] = with;
      }
    for (int i = 0; i < t; i++) {
      const float2 with = simd_sum(ks_own[i] * float2(k, q));
      if (lane == 0) links[(t * G_MOST + i) * 4 + sg] = with;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int gates = 2 * (p.key_heads + p.value_heads) * 128 + head;
  float fade[8];
  for (int t = 0; t < count; t++) fade[t] = exp(decay[head].x * softplus(x[tiled(text.row + t, gates + p.value_heads, p.inputs)] + decay[head].y));

  // What each waiting update still counts for in this column, and what the stored table counts for.
  float held = w.fold ? 1.0f : fade[0], u_held[RING];
  for (int m = text.position - 1; m >= w.first; m--) {
    u_held[m % RING] = held * pairs[(m % RING) * 256 + 128 + j];
    held *= fades[m % RING];
  }

  // One pass over this column of the table: S'k and S'q for all tokens.
  float2 got[8];
  for (int t = 0; t < count; t++) got[t] = 0;
  for (int i = 0; i < 32; i++) {
    const int place = own * 4096 + ((i / 2) * 16 + j / 8) * 16 + ((j & 4) << 1 | (i & 1) << 2 | (j & 3));
    float4 s = w.empty ? 0.0f : stored<half4>(state, place);
    if (w.fold) {
      s *= held;
      for (int m = w.first; m < text.position; m++) s += u_held[m % RING] * ((device float4*)(pairs + (m % RING) * 256))[i];
      store<half4>(state, place, s);
    }
    for (int t = 0; t < count; t++) got[t] += float2(dot(s, ((threadgroup float4*)ks)[t * 32 + i]), dot(s, ((threadgroup float4*)qs)[t * 32 + i]));
  }

  // The tokens one after the other: each needs the updates of those before it.
  float out[8], us[8], k_unit[8], news[8], later = 1;
  for (int t = 0; t < count; t++) {
    const float3 all = sums[t * 4] + sums[t * 4 + 1] + sums[t * 4 + 2] + sums[t * 4 + 3];
    k_unit[t] = rsqrt(all.x + 1e-6f);
    const float q_unit = rsqrt(all.y + 1e-6f) * 0.08838834764831845f;  // 1 / sqrt(128)
    float2 g = got[t] * (w.fold ? fade[0] : held);
    if (!w.fold)
      for (int m = w.first; m < text.position; m++) {
        threadgroup const float2* with = waits + t * 4 * RING + m % RING;
        g += u_held[m % RING] * (with[0] + with[RING] + with[2 * RING] + with[3 * RING]);
      }
    if (t > 0) g *= later *= fade[t];
    for (int i = 0; i < t; i++) {
      threadgroup const float2* with = links + (t * G_MOST + i) * 4;
      news[i] *= fade[t];
      g += news[i] * (with[0] + with[1] + with[2] + with[3]);
    }
    const float beta = sigmoid(x[tiled(text.row + t, gates, p.inputs)]);
    us[t] = beta * (vs_own[t] - k_unit[t] * g.x);
    news[t] = us[t] * k_unit[t];
    out[t] = q_unit * (g.y + k_unit[t] * all.z * us[t]);
    const float square = simd_sum(out[t] * out[t]);
    if (lane == 0) squares[t * 4 + sg] = square;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);  // everyone has read the pairs

  if (j == 0 && (w.fold || text.position == text.base)) folded[own] = text.position;
  for (int t = 0; t < count; t++) {
    const int place = (text.position + t) % RING;
    pairs[place * 256 + j] = ks_own[t] * k_unit[t];
    pairs[place * 256 + 128 + j] = us[t];
    if (j == 0) fades[place] = fade[t];
    const float unit = rsqrt((squares[t * 4] + squares[t * 4 + 1] + squares[t * 4 + 2] + squares[t * 4 + 3]) / 128 + p.eps);
    const float z = x[tiled(text.row + t, (2 * p.key_heads + p.value_heads + head) * 128 + j, p.inputs)];
    y[tiled(text.row + t, head * 128 + j, p.value_heads * 16)] = half(out[t] * unit * scale[j] * silu(z));
  }
}

// Many tokens of one text, for one head. 16 SIMD groups, each with 8 value channels.
[[kernel, max_total_threads_per_threadgroup(512)]] void gdn_scan(device const half2* x [[buffer(0)]], device const Segment* segments [[buffer(1)]], device const float4* conv [[buffer(2)]],
                         device const float2* decay [[buffer(3)]], device const float* scale [[buffer(4)]], device const half* past [[buffer(5)]],
                         device float* state [[buffer(6)]], device const float* pairs [[buffer(7)]], device const float* fades [[buffer(8)]],
                         device const int* folded [[buffer(9)]], device half2* y [[buffer(10)]], constant Gdn& p [[buffer(11)]], threadgroup float2* shared [[threadgroup(0)]],
                         uint2 group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  const Segment text = segments[group.x];
  const int head = group.y, key_head = head * p.key_heads / p.value_heads;
  const int channels = (2 * p.key_heads + p.value_heads) * 128, own = text.slot * p.value_heads + head;
  const ushort2 at = spot(lane);
  const ushort r = at.y, c = at.x;  // this thread's token (or key channel), and the first of its two columns
  pairs += own * RING * 256;
  fades += own * RING;
  past += text.slot * RING * channels;
  threadgroup float2* keys = shared;             // [16 tiles][32]
  threadgroup float2* queries = shared + 512;    // [16 tiles][32]
  threadgroup float2* key_key = shared + 1024;   // [16 parts][32]
  threadgroup float2* query_key = shared + 1536; // [16 parts][32]
  threadgroup float* squares = (threadgroup float*)(shared + 2048);  // [3][8 tokens][16 parts]

  // The state after everything before this text, 8 of its columns: S[key tile] with rows = key, columns = value.
  mat S[16];
  {
    const Waiting w = waiting(text.position, text.base, folded[own], 0);
    float held = 1;
    float2 u[RING];
    for (int m = text.position - 1; m >= w.first; m--) {
      u[m % RING] = held * ((device const float2*)(pairs + (m % RING) * 256 + 128 + sg * 8 + c))[0];
      held *= fades[m % RING];
    }
    for (int i = 0; i < 16; i++) {
      const int tile = own * 16384 + (i * 16 + sg) * 64;
      float2 s = w.empty ? 0.0f : held * float2(stored<half>(state, tile + cell(c, r)), stored<half>(state, tile + cell(c + 1, r)));
      for (int m = w.first; m < text.position; m++) s += u[m % RING] * pairs[(m % RING) * 256 + i * 8 + r];
      mine(S[i]) = s;
    }
  }

  const int tiles[3] = {key_head * 16 + sg, (p.key_heads + key_head) * 16 + sg, (2 * p.key_heads + head) * 16 + sg};
  const int z_tile = (2 * p.key_heads + p.value_heads + head) * 16 + sg, gates = 2 * (p.key_heads + p.value_heads) * 128 + head;
  const float2 weight = float2(scale[sg * 8 + c], scale[sg * 8 + c + 1]);

  for (int start = 0; start < text.count; start += 8) {
    device const half2* line = x + ((text.row + start) / 8) * p.inputs * 32;

    // The convolution, for 8 tokens and 8 channels of q, k and v.
    float2 qkv[3];
    for (int n = 0; n < 3; n++) {
      device const float4* f = conv + tiles[n] * 8 + c;
      float2 sum = 0;
      for (int back = 0; back < 4; back++) {
        const int t = start + r - back, place = text.position + t;
        float2 v = 0;
        if (t >= 0) v = float2(x[(((text.row + t) / 8) * p.inputs + tiles[n]) * 32 + holder(t & 7, c)]);
        else if (place >= 0) v = float2(((device const half2*)(past + (place % RING) * channels + tiles[n] * 8 + c))[0]);
        sum += v * float2(f[0][3 - back], f[1][3 - back]);
      }
      qkv[n] = silu(sum);
    }
    mat Q, K, part;
    mine(Q) = qkv[0];
    mine(K) = qkv[1];
    queries[sg * 32 + lane] = qkv[0];
    keys[sg * 32 + lane] = qkv[1];
    const mat Kt = flip(K, lane);
    simdgroup_multiply(part, K, Kt);
    key_key[sg * 32 + lane] = mine(part);
    simdgroup_multiply(part, Q, Kt);
    query_key[sg * 32 + lane] = mine(part);
    float2 square = float2(dot(qkv[1], qkv[1]), dot(qkv[0], qkv[0]));
    square += simd_shuffle_xor(square, 1);
    square += simd_shuffle_xor(square, 8);
    if (c == 0) {
      squares[r * 16 + sg] = square.x;
      squares[128 + r * 16 + sg] = square.y;
    }

    // Decay (as a running sum of logarithms) and update strength. Threads 0-7 take a token each; empty rows do nothing.
    const bool real = lane < 8 && start + lane < text.count;
    const float b = real ? float(((device const half*)line)[(gates / 8) * 64 + cell(lane, gates % 8)]) : 0.0f;
    const int alpha = gates + p.value_heads;
    const float a = real ? float(((device const half*)line)[(alpha / 8) * 64 + cell(lane, alpha % 8)]) : 0.0f;
    const float fades_here = simd_prefix_inclusive_sum(real ? decay[head].x * softplus(a + decay[head].y) : 0.0f);
    const float betas = real ? sigmoid(b) : 0.0f;
    const float faded = simd_shuffle(fades_here, r), beta = simd_shuffle(betas, r), faded_end = simd_shuffle(fades_here, 7);
    const float2 faded_c = float2(simd_shuffle(fades_here, c), simd_shuffle(fades_here, c + 1));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4* sums = (threadgroup const float4*)squares;
    const float4 one = 1;
    const float k_unit = rsqrt(dot(sums[r * 4] + sums[r * 4 + 1] + sums[r * 4 + 2] + sums[r * 4 + 3], one) + 1e-6f);
    const float q_unit = rsqrt(dot(sums[32 + r * 4] + sums[33 + r * 4] + sums[34 + r * 4] + sums[35 + r * 4], one) + 1e-6f) * 0.08838834764831845f;
    const float2 k_unit_c = float2(simd_shuffle(k_unit, holder(c, 0)), simd_shuffle(k_unit, holder(c + 1, 0)));
    float2 kk = 0, qk = 0;
    for (int s = 0; s < 16; s++) {
      kk += key_key[s * 32 + lane];
      qk += query_key[s * 32 + lane];
    }
    // How much an earlier token of these 8 (column) counts for a later one (row).
    const float2 link = k_unit_c * exp(min(faded - faded_c, 0.0f));
    kk *= link * (beta * k_unit);
    qk *= link * q_unit * float2(c <= r, c + 1 <= r);

    // What the state holds for these tokens.
    mat P(0), Y(0), k, q;
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
      mine(k) = keys[i * 32 + lane];
      mine(q) = queries[i * 32 + lane];
      simdgroup_multiply_accumulate(P, k, S[i], P);
      simdgroup_multiply_accumulate(Y, q, S[i], Y);
    }

    // The 8 updates, one after the other: each needs the ones before it.
    float2 u = beta * (qkv[2] - (k_unit * exp(faded)) * mine(P));
    for (ushort m = 0; m < 7; m++) {
      const float2 before = simd_shuffle(u, holder(m, c)), link_m = simd_shuffle(kk, holder(r, m & 6));
      if (r > m) u -= link_m[m & 1] * before;
    }
    mat U, L;
    mine(U) = u;
    mine(L) = qk;
    mine(Y) *= q_unit * exp(faded);
    simdgroup_multiply_accumulate(Y, L, U, Y);

    // Into the state.
    mine(U) = u * (k_unit * exp(faded_end - faded));
    const float rest = exp(faded_end);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
      threadgroup const float* tile = (threadgroup const float*)(keys + i * 32);
      mine(k) = float2(tile[cell(c, r)], tile[cell(c + 1, r)]);
      mine(S[i]) *= rest;
      simdgroup_multiply_accumulate(S[i], k, U, S[i]);
    }

    // Normalise the answer over the head's 128 channels, and gate it with silu(z).
    float whole = dot(mine(Y), mine(Y));
    whole += simd_shuffle_xor(whole, 1);
    whole += simd_shuffle_xor(whole, 8);
    if (c == 0) squares[256 + r * 16 + sg] = whole;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float unit = rsqrt(dot(sums[64 + r * 4] + sums[65 + r * 4] + sums[66 + r * 4] + sums[67 + r * 4], one) / 128 + p.eps);
    y[(((text.row + start) / 8) * p.value_heads * 16 + head * 16 + sg) * 32 + lane] =
        half2(mine(Y) * unit * weight * silu(float2(line[z_tile * 32 + lane])));
  }

  for (int i = 0; i < 16; i++) {
    const int tile = own * 16384 + (i * 16 + sg) * 64;
    store<half>(state, tile + cell(c, r), mine(S[i]).x);
    store<half>(state, tile + cell(c + 1, r), mine(S[i]).y);
  }
}

// After gdn_scan: keeps the last tokens of each text for the next convolution. One thread per text and channel.
[[kernel]] void gdn_keep(device const half* x [[buffer(0)]], device const Segment* segments [[buffer(1)]], device half* past [[buffer(2)]],
                         constant Gdn& p [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
  const Segment text = segments[id.x];
  const int channels = (2 * p.key_heads + p.value_heads) * 128;
  for (int t = max(0, text.count - 3); t < text.count; t++)
    past[(text.slot * RING + (text.position + t) % RING) * channels + id.y] = x[tiled(text.row + t, id.y, p.inputs)];
}
