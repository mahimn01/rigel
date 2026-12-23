// The recurrent layers of Qwen3.5 ("gated delta net").
//
// Each head keeps a 128 x 128 table S. For every token:
//   S = g S;  u = beta (v - S'k);  S = S + k u';  answer = S'q        (' = transposed)
// q, k and v come out of a short convolution over the last 4 tokens.
//
// Writing one token per text, the time goes into moving S. So gdn_step only reads it: the last few updates wait as
// pairs (k, u) and are worked into S every FOLD tokens, a different head each time. gdn_scan reads long texts: 8 tokens
// at a time, with S in the registers of 16 SIMD groups, 8 columns each.
//
// S is stored as 8x8 tiles [k / 8][v / 8] whose rows are v and whose columns are k, so 4 values along k are neighbours.

struct Gdn {
  int key_heads, value_heads;
  int inputs;  // tiles per row of the projected input: query | key | value | z | beta | alpha
  int phase;   // moves the folding, so that the layers take turns
  float eps;
};

constant int FOLD = 8;

// The updates that wait for one head: pairs first..end-1. The next one goes to `now`. If now = 0, it is time to fold.
struct Waiting {
  int now, first, end;
  bool empty;  // the stored table is from an earlier text and counts as zero
};
inline Waiting waiting(int position, int base, int turn) {
  Waiting w;
  w.now = (position + turn) % FOLD;
  w.end = w.now ? w.now : FOLD;
  w.first = w.end - min(position - base, w.end);
  w.empty = base == 0 && position <= w.end;
  return w;
}

inline float softplus(float x) { return max(x, 0.0f) + log(1.0f + exp(-abs(x))); }
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// One new token for one head. 128 threads, one per value channel.
[[kernel]] void gdn_step(device const half* x [[buffer(0)]], device const Row* rows [[buffer(1)]], device const float4* conv [[buffer(2)]],
                         device const float2* decay [[buffer(3)]], device const float* scale [[buffer(4)]], device half* past [[buffer(5)]],
                         device float4* state [[buffer(6)]], device float* pairs [[buffer(7)]], device float* fades [[buffer(8)]],
                         device half* y [[buffer(9)]], constant Gdn& p [[buffer(10)]], threadgroup float* shared [[threadgroup(0)]],
                         uint2 group [[threadgroup_position_in_grid]], ushort j [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const int row = group.x, head = group.y, key_head = head * p.key_heads / p.value_heads;
  const Row me = rows[row];
  if (me.slot < 0) return;
  const int channels = (2 * p.key_heads + p.value_heads) * 128, own = me.slot * p.value_heads + head;
  state += own * 4096;
  pairs += own * FOLD * 256;
  fades += own * FOLD;
  threadgroup float* ks = shared;
  threadgroup float* qs = shared + 128;
  threadgroup float3* sums = (threadgroup float3*)(shared + 256);   // [4]
  threadgroup float2* waits = (threadgroup float2*)(shared + 272);  // [4][FOLD]
  threadgroup float* squares = shared + 336;                        // [4], apart from `sums`: slower threads may still be reading those

  // The convolution over this token and the three before it, then SiLU.
  float qkv[3];
  device half* ring = past + me.slot * 4 * channels;
  for (int n = 0; n < 3; n++) {
    const int c = (n == 2 ? 2 * p.key_heads + head : n * p.key_heads + key_head) * 128 + j;
    float4 last = 0;
    last.w = x[tiled(row, c, p.inputs)];
    for (int back = 1; back < 4 && back <= me.position; back++) last[3 - back] = ring[((me.position - back) & 3) * channels + c];
    if (n == 2 || head * p.key_heads % p.value_heads == 0) ring[(me.position & 3) * channels + c] = half(last.w);  // two heads may share q and k
    qkv[n] = silu(dot(last, conv[c]));
  }
  const float q = qkv[0], k = qkv[1], v = qkv[2];

  // Lengths of q and k, and how both relate to the waiting updates.
  const Waiting w = waiting(me.position, me.base, head + p.phase);
  const bool fold = w.now == 0;
  ks[j] = k;
  qs[j] = q;
  const float3 part = simd_sum(float3(k * k, q * q, k * q));
  if (lane == 0) sums[sg] = part;
  if (!fold)
    for (int m = w.first; m < w.end; m++) {
      const float2 with = simd_sum(pairs[m * 256 + j] * float2(k, q));
      if (lane == 0) waits[sg * FOLD + m] = with;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float3 all = sums[0] + sums[1] + sums[2] + sums[3];
  const float k_unit = rsqrt(all.x + 1e-6f), q_unit = rsqrt(all.y + 1e-6f) * 0.08838834764831845f;  // 1 / sqrt(128)

  const int gates = 2 * (p.key_heads + p.value_heads) * 128 + head;
  const float beta = sigmoid(x[tiled(row, gates, p.inputs)]);
  const float fade = exp(decay[head].x * softplus(x[tiled(row, gates + p.value_heads, p.inputs)] + decay[head].y));

  // What each waiting update still counts for in this column, and what the stored table counts for.
  float held = fold ? 1.0f : fade, u_held[FOLD];
  for (int m = w.end - 1; m >= w.first; m--) {
    u_held[m] = held * pairs[m * 256 + 128 + j];
    held *= fades[m];
  }

  // One pass over this column of the table: S'k and S'q.
  float2 got = 0;
  for (int i = 0; i < 32; i++) {
    device float4& place = state[((i / 2) * 16 + j / 8) * 16 + ((j & 4) << 1 | (i & 1) << 2 | (j & 3))];
    float4 s = w.empty ? 0.0f : place;
    if (fold) {
      s *= held;
      for (int m = w.first; m < w.end; m++) s += u_held[m] * ((device float4*)(pairs + m * 256))[i];
      if (w.first < w.end) place = s;
    }
    got += float2(dot(s, ((threadgroup float4*)ks)[i]), dot(s, ((threadgroup float4*)qs)[i]));
  }
  got *= fold ? fade : held;
  if (!fold)
    for (int m = w.first; m < w.end; m++) got += u_held[m] * (waits[m] + waits[FOLD + m] + waits[2 * FOLD + m] + waits[3 * FOLD + m]);
  const float u = beta * (v - k_unit * got.x);
  const float out = q_unit * (got.y + k_unit * all.z * u);

  const float square = simd_sum(out * out);
  if (lane == 0) squares[sg] = square;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);  // everyone has read the pairs
  pairs[w.now * 256 + j] = k * k_unit;
  pairs[w.now * 256 + 128 + j] = u;
  if (j == 0) fades[w.now] = fade;

  const float unit = rsqrt((squares[0] + squares[1] + squares[2] + squares[3]) / 128 + p.eps);
  const float z = x[tiled(row, (2 * p.key_heads + p.value_heads + head) * 128 + j, p.inputs)];
  y[tiled(row, head * 128 + j, p.value_heads * 16)] = half(out * unit * scale[j] * silu(z));
}

// Many tokens of one text, for one head. 16 SIMD groups, each with 8 value channels.
[[kernel, max_total_threads_per_threadgroup(512)]] void gdn_scan(device const half2* x [[buffer(0)]], device const Segment* segments [[buffer(1)]], device const float4* conv [[buffer(2)]],
                         device const float2* decay [[buffer(3)]], device const float* scale [[buffer(4)]], device const half* past [[buffer(5)]],
                         device float* state [[buffer(6)]], device const float* pairs [[buffer(7)]], device const float* fades [[buffer(8)]],
                         device half2* y [[buffer(9)]], constant Gdn& p [[buffer(10)]], threadgroup float2* shared [[threadgroup(0)]],
                         uint2 group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  const Segment text = segments[group.x];
  const int head = group.y, key_head = head * p.key_heads / p.value_heads;
  const int channels = (2 * p.key_heads + p.value_heads) * 128, own = text.slot * p.value_heads + head;
  const ushort2 at = spot(lane);
  const ushort r = at.y, c = at.x;  // this thread's token (or key channel), and the first of its two columns
  state += own * 16384;
  pairs += own * FOLD * 256;
  fades += own * FOLD;
  past += text.slot * 4 * channels;
  threadgroup float2* keys = shared;             // [16 tiles][32]
  threadgroup float2* queries = shared + 512;    // [16 tiles][32]
  threadgroup float2* key_key = shared + 1024;   // [16 parts][32]
  threadgroup float2* query_key = shared + 1536; // [16 parts][32]
  threadgroup float* squares = (threadgroup float*)(shared + 2048);  // [3][8 tokens][16 parts]

  // The state after everything before this text, 8 of its columns: S[key tile] with rows = key, columns = value.
  mat S[16];
  {
    const Waiting w = waiting(text.position, text.base, head + p.phase);
    float held = 1;
    float2 u[FOLD];
    for (int m = w.end - 1; m >= w.first; m--) {
      u[m] = held * ((device const float2*)(pairs + m * 256 + 128 + sg * 8 + c))[0];
      held *= fades[m];
    }
    for (int i = 0; i < 16; i++) {
      device const float* tile = state + (i * 16 + sg) * 64;
      float2 s = w.empty ? 0.0f : held * float2(tile[cell(c, r)], tile[cell(c + 1, r)]);
      for (int m = w.first; m < w.end; m++) s += u[m] * pairs[m * 256 + i * 8 + r];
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
        else if (place >= 0) v = float2(((device const half2*)(past + (place & 3) * channels + tiles[n] * 8 + c))[0]);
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
    device float* tile = state + (i * 16 + sg) * 64;
    tile[cell(c, r)] = mine(S[i]).x;
    tile[cell(c + 1, r)] = mine(S[i]).y;
  }
}

// After gdn_scan: keeps the last tokens of each text for the next convolution. One thread per text and channel.
[[kernel]] void gdn_keep(device const half* x [[buffer(0)]], device const Segment* segments [[buffer(1)]], device half* past [[buffer(2)]],
                         constant Gdn& p [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
  const Segment text = segments[id.x];
  const int channels = (2 * p.key_heads + p.value_heads) * 128;
  for (int t = max(0, text.count - 3); t < text.count; t++)
    past[(text.slot * 4 + ((text.position + t) & 3)) * channels + id.y] = x[tiled(text.row + t, id.y, p.inputs)];
}
