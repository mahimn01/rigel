// Choosing the next token on the GPU: penalty (already in the scores), temperature, top-k, top-p, draw.
//
// The scores come with the best one of every block of 64 tokens. The best token overall is in the best block; taking it
// out and noting the block's next best gives the second, and so on. That is exact and never sorts the vocabulary.
// Each thread looks after a few neighbouring stretches of 16 blocks and remembers the best of each stretch.
// Without a top-k, draw() goes through all tokens instead.
// Further down: filing the tokens, and looking up the scores of given tokens instead of choosing one.

struct Choose {
  int blocks;  // vocabulary / 64
  int room;    // blocks per row in `tops`: 512 x S_PARTS
  int length;  // places per text in `texts`
};
constant int S_PARTS [[function_constant(7)]];  // stretches per thread

constant int MOST = 64;      // largest top-k
constant int BROKEN = -1;    // written instead of a token if a number inside the model became too large for 16 bits

// Philox 4x32-10: turns (seed, position) into random bits, so a text's draws do not depend on what else is in the batch.
inline uint4 philox(uint4 c, uint2 key) {
  for (int n = 0; n < 10; n++, key += uint2(0x9E3779B9, 0xBB67AE85)) {
    const uint2 lo = uint2(0xD2511F53, 0xCD9E8D57) * c.xz, hi = mulhi(uint2(0xD2511F53, 0xCD9E8D57), c.xz);
    c = uint4(hi.y ^ c.y ^ key.x, lo.y, hi.x ^ c.w ^ key.y, lo.x);
  }
  return c;
}

// Random numbers with which a draw becomes a contest: the candidate with the largest log(share) + noise wins, and each wins as
// often as its share says (the "Gumbel-max trick"). A tiny change of the shares then seldom changes the winner.
inline float4 noise(uint4 bits) {
  const float4 u = min((float4(bits) + 0.5f) * 0x1p-32f, 0.9999999f);
  return -log(select(-log(1 - u), u + u * u * (0.5f + u / 3), u < 0.01f));  // 1 - u would lose the digits of a small u
}

// Draws one of all tokens. The first contest is between stretches of 64 tokens (those that one thread has in 32 neighbouring
// blocks), the second one between the tokens of the winner. With top_p < 1, a token that is not among the likeliest ones is
// dropped and another one drawn, which gives the same odds as sorting the vocabulary. The sums are 32-bit numbers: as in other
// libraries, a token that is on the edge of top_p to the seventh digit may count as in or out. scores: of this row and this
// thread; best: the highest score; place: position of the new token.
inline int draw(device const float2* scores, int blocks, Choice how, float best, int fallback, int place, ushort lane) {
  for (int turn = 0; turn < 256; turn++) {  // each turn succeeds with a probability of at least top_p
    float own = 0, top = -1e30f;
    int stretch = 0;
    float4 extra = 0;
    for (int n = 0; n * 32 < blocks; n++) {
      float sum = 0;
      for (int b = n * 32; b < min(n * 32 + 32, blocks); b++) {
        const float2 share = exp((scores[b * 256] - best) / how.heat);
        sum += share.x + share.y;
      }
      own += sum;
      if (n % 4 == 0) extra = noise(philox(uint4(place, turn, 1, (n / 4) * 32 + lane), how.seed));
      const float value = log(max(sum, 1e-37f)) + extra[n % 4];
      if (value > top) top = value, stretch = n;
    }
    const ushort winner = simd_min(top == simd_max(top) ? lane : ushort(31));

    int token = 0;
    float score = 0;
    top = -1e30f;
    for (int i = 0; i < 32 && stretch * 32 + i < blocks; i++) {
      const int b = stretch * 32 + i;
      if (i % 2 == 0) extra = noise(philox(uint4(place, turn, 2, i / 2), how.seed));
      const float2 v = scores[b * 256], value = (v - best) / how.heat + (i % 2 ? extra.zw : extra.xy);
      if (value.x > top) top = value.x, score = v.x, token = b * 64 + lane * 2;
      if (value.y > top) top = value.y, score = v.y, token = b * 64 + lane * 2 + 1;
    }
    token = simd_shuffle(token, winner);
    score = simd_shuffle(score, winner);
    if (how.top_p >= 1) return token;

    float better = 0;
    for (int b = 0; b < blocks; b++) {
      const float2 v = scores[b * 256];
      const int2 t = b * 64 + lane * 2 + int2(0, 1);
      const float2 share = select(float2(0), exp((v - best) / how.heat), v > score || (v == score && t < token));
      better += share.x + share.y;
    }
    if (simd_sum(better) < how.top_p * simd_sum(own)) return token;
  }
  return fallback;
}

// The penalty of guessed tokens. The scores of a row only know what is certain about its text; if the guesses up to this row
// are right, it contains them, too. One SIMD group per row.
[[kernel]] void amend(device float2* scores [[buffer(0)]], device float* tops [[buffer(1)]], device const Row* rows [[buffer(2)]],
                      device const Choice* choices [[buffer(3)]], device const uint* seen [[buffer(4)]], device const int* texts [[buffer(5)]],
                      constant Choose& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const Row me = rows[row];
  if (me.slot < 0) return;
  const float penalty = choices[me.slot].penalty;
  if (penalty == 0) return;
  scores += (row / 8) * p.blocks * 256 + (lane / 4) * 32 + holder(row % 8, (lane % 4) * 2);
  device const int* text = texts + me.slot * p.length + me.position;
  for (int n = 0; n < me.guesses; n++) {
    const int token = text[-n], block = token / 64;
    bool done = seen[me.slot * p.blocks * 2 + token / 32] >> (token % 32) & 1;
    for (int i = 0; i < n; i++) done = done || text[-i] == token;
    if (done) continue;
    const float2 v = scores[block * 256] - penalty * float2(block * 64 + lane * 2 + int2(0, 1) == token);
    scores[block * 256] = v;
    const float top = simd_max(max(v.x, v.y));
    if (lane == 0) tops[row * p.room + block] = top;
  }
}

// One SIMD group per row.
[[kernel]] void choose(device const float2* scores [[buffer(0)]], device float* tops [[buffer(1)]], device const Row* rows [[buffer(2)]],
                       device const Choice* choices [[buffer(3)]], device int* chosen [[buffer(4)]],
                       constant Choose& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const Row me = rows[row];
  if (me.slot < 0) return;
  const Choice how = choices[me.slot];
  const int k = how.heat > 0 ? clamp(how.top_k, 1, MOST) : 1, none = 0x7fffffff;
  scores += (row / 8) * p.blocks * 256 + (lane / 4) * 32 + holder(row % 8, (lane % 4) * 2);
  device float4* stretches = (device float4*)(tops + row * p.room) + lane * S_PARTS * 4;
  if (simd_any(any((as_type<uint2>(scores[0]) & 0x7f800000) == 0x7f800000))) {  // looks at the bits, because the compiler assumes that all numbers are finite
    if (lane == 0) chosen[row] = BROKEN;
    return;
  }

  float peak[16];
#pragma clang loop unroll(full)
  for (int s = 0; s < S_PARTS; s++) {
    const float4 most = max(max(stretches[s * 4], stretches[s * 4 + 1]), max(stretches[s * 4 + 2], stretches[s * 4 + 3]));
    peak[s] = max(max(most.x, most.y), max(most.z, most.w));
  }

  float2 value = 0;  // entry `lane` and entry `lane + 32` of the ranking
  int2 token = 0;
  float last_value = 2e30f, first_value = 0;
  int last_token = -1;
  for (int n = 0; n < k; n++) {
    // The best block, the first one if several are equal.
    float best = peak[0];
#pragma clang loop unroll(full)
    for (int s = 1; s < S_PARTS; s++) best = max(best, peak[s]);
    const float top = simd_max(best);
    int own = none, part = 0;
    float4 stretch[4];
    if (best == top) {
      while (peak[part] != top) part++;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) stretch[i] = stretches[part * 4 + i];
      own = 0;
      while (stretch[own / 4][own % 4] != top) own++;
    }
    const int block = simd_min(own == none ? none : (lane * S_PARTS + part) * 16 + own);

    // Its best token that has not been taken yet, and what is left in it after that.
    const float2 v = scores[block * 256];
    const int2 t = block * 64 + lane * 2 + int2(0, 1);
    float2 open = select(float2(-2e30f), v, v < last_value || (v == last_value && t > last_token));
    last_value = simd_max(max(open.x, open.y));
    last_token = simd_min(open.x == last_value ? t.x : open.y == last_value ? t.y : none);
    if (n == 0) first_value = last_value;
    if (n % 32 == lane) value[n / 32] = last_value, token[n / 32] = last_token;
    open = select(float2(-2e30f), v, v < last_value || (v == last_value && t > last_token));
    const float left = simd_max(max(open.x, open.y));
    if (own != none && block == (lane * S_PARTS + part) * 16 + own) {
      stretch[own / 4][own % 4] = left;
      stretches[part * 4 + own / 4] = stretch[own / 4];
      const float4 most = max(max(stretch[0], stretch[1]), max(stretch[2], stretch[3]));
      peak[part] = max(max(most.x, most.y), max(most.z, most.w));
    }
  }

  int next = simd_broadcast_first(token.x);
  if (how.heat > 0 && how.top_k == 0) {
    next = draw(scores, p.blocks, how, first_value, next, me.position + 1, lane);
  } else if (how.heat > 0) {
    const int2 rank = int2(lane, lane + 32);
    const float2 share = select(float2(0), exp((value - first_value) / how.heat), rank < k);
    float2 sum = simd_prefix_inclusive_sum(share);
    sum.y += simd_broadcast(sum.x, 31);
    const bool2 kept = rank < k && (rank == 0 || how.top_p >= 1 || sum - share < how.top_p * simd_broadcast(sum.y, 31));
    // The noise belongs to the token, not to its rank: two tokens that change places in the ranking then keep their chances.
    const float2 extra = float2(noise(philox(uint4(me.position + 1, 0, 3, token.x / 4), how.seed))[token.x % 4],
                                noise(philox(uint4(me.position + 1, 0, 3, token.y / 4), how.seed))[token.y % 4]);
    const float2 worth = select(float2(-2e30f), (value - first_value) / how.heat + extra, kept);
    const float most = simd_max(max(worth.x, worth.y));
    next = simd_min(worth.x == most ? token.x : worth.y == most ? token.y : none);
  }
  if (lane == 0) chosen[row] = next;
}

// Files the chosen tokens of each text. As long as a guess is the token that has just been chosen for its place, the row
// after it has worked with the right text, and its choice counts, too. What the first wrong guess has led to is dropped.
[[kernel]] void settle(device const Segment* parts [[buffer(0)]], device const int* chosen [[buffer(1)]], device const Choice* choices [[buffer(2)]],
                       device uint* seen [[buffer(3)]], device int* texts [[buffer(4)]], device int* last [[buffer(5)]], device int* failed [[buffer(6)]],
                       constant Choose& p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
  const Segment me = parts[id];
  if (me.count <= 0) return;
  device int* text = texts + me.slot * p.length + me.position + 1;
  int n = 0;
  for (bool right = true; right; n++) {
    const int token = me.position + 1 + n < choices[me.slot].forced ? text[n] : chosen[me.row + n];
    right = n + 1 < me.count && text[n] == token;
    text[n] = token;
    if (token >= 0) seen[me.slot * p.blocks * 2 + token / 32] |= 1u << (token % 32);
  }
  last[me.slot] = me.position + n;
  if (failed[me.slot] >= me.position + n && failed[me.slot] < me.position + me.count) failed[me.slot] = 0x7fffffff;  // that was a wrong guess
}

// ---------- Looking up scores ----------

struct Measure {
  int blocks, room;  // as above
};

// For each row the logarithm of the sum of e^score over the vocabulary (a token's log-probability is its score minus
// this), and the entropy of the next token. One SIMD group per row. `tops` must be as the multiplication left it.
[[kernel]] void measure(device const float2* scores [[buffer(0)]], device const float4* tops [[buffer(1)]], device float2* totals [[buffer(2)]],
                        constant Measure& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  scores += (row / 8) * p.blocks * 256 + (lane / 4) * 32 + holder(row % 8, (lane % 4) * 2);
  tops += row * p.room / 4;
  float4 most = -2e30f;
  for (int i = lane; i < p.room / 4; i += 32) most = max(most, tops[i]);
  const float best = simd_max(max(max(most.x, most.y), max(most.z, most.w)));
  float2 sum = 0, weighted = 0;
  for (int b = 0; b < p.blocks; b++) {
    const float2 v = scores[b * 256] - best, share = exp(v);
    sum += share;
    weighted += share * v;
  }
  const float whole = simd_sum(sum.x + sum.y);
  if (lane == 0) totals[row] = float2(best + log(whole), log(whole));
  const float mean = simd_sum(weighted.x + weighted.y) / whole;
  if (lane == 0) totals[row].y -= mean;
}

// Score and log-probability of single tokens. asks: (row, token).
[[kernel]] void lookup(device const float* scores [[buffer(0)]], device const float2* totals [[buffer(1)]], device const int2* asks [[buffer(2)]],
                       device float2* answers [[buffer(3)]], constant int& tiles [[buffer(4)]], uint id [[thread_position_in_grid]]) {
  const float v = scores[tiled(asks[id].x, asks[id].y, tiles)];
  answers[id] = float2(v, v - totals[asks[id].x].x);
}

// Log-probability of the token that now follows each row, and the entropy of that choice.
[[kernel]] void note(device const float* scores [[buffer(0)]], device const float2* totals [[buffer(1)]], device const Row* rows [[buffer(2)]],
                     device const int* texts [[buffer(3)]], device float2* logs [[buffer(4)]], constant Choose& p [[buffer(5)]], uint row [[thread_position_in_grid]]) {
  if (rows[row].slot < 0) return;
  const int at = rows[row].slot * p.length + rows[row].position + 1;
  logs[at] = float2(scores[tiled(row, max(texts[at], 0), p.blocks * 8)] - totals[row].x, totals[row].y);
}
