// Guessing ahead: which rows the next writing step works on.
//
// Every text needs one row for its last token. The other rows of the step go to guesses: the last few tokens of a text often
// stand somewhere earlier in it, and what followed them there may well come again. A guessed token is put behind the last one
// and gets a row as if it were certain. The step then chooses a token after every row, and settle() keeps those whose guesses
// were right. A text draws its random numbers by their place in it, so apart from rounding it is the same text with and
// without guesses.
//
// A guess costs only its arithmetic: weights, tables and history are read for the text's other row anyway.

// A text that is being written, as the CPU sees it.
struct Turn {
  int slot;   // -1: none
  int base;   // the recurrent state of the slot was last complete after this many tokens
  int limit;  // the text must not get longer than this
};
constant int LONGEST = 32;  // most tokens that are compared
constant int STEPS = 8;     // most rows per text

constant int LEVELS = 64;   // how likely a guess is, in steps of 1 / LEVELS

// Before the steps: which texts go on, and nothing has been counted yet. A single thread.
[[kernel]] void set_turns(device const Turn* from [[buffer(0)]], device Turn* to [[buffer(1)]], device int* tally [[buffer(2)]], constant int& slots [[buffer(3)]]) {
  for (int t = 0; t < slots; t++) to[t] = from[t];
  for (int level = 0; level <= LEVELS; level++) tally[level] = 0;
}

// After them, for the CPU: the place of each text's last token, and the tally: how many guesses of each level there were to
// choose from, and in place 0 how many tokens the chosen ones promise, in steps of 1 / LEVELS.
[[kernel]] void report(device const Turn* turns [[buffer(0)]], device const int* last [[buffer(1)]], device const int* tally [[buffer(2)]],
                       device int* places [[buffer(3)]], device int* levels [[buffer(4)]], constant int& slots [[buffer(5)]]) {
  for (int t = 0; t < slots; t++) places[t] = turns[t].slot < 0 ? -1 : last[turns[t].slot];
  for (int level = 0; level <= LEVELS; level++) levels[level] = tally[level];
}

// Where the end of each text stands earlier in it: the place with the longest match, the latest one if several are equal.
// found = (tokens that match, place of the last of them). One threadgroup per text.
[[kernel]] void find(device const Turn* turns [[buffer(0)]], device const int* last [[buffer(1)]], device const int* texts [[buffer(2)]], device int2* found [[buffer(3)]],
                     constant int& length [[buffer(4)]], threadgroup int* tops [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]],
                     ushort id [[thread_index_in_threadgroup]], ushort threads [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort sgs [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const Turn me = turns[group];
  if (me.slot < 0) return;
  device const int* text = texts + me.slot * length;
  const int end = last[me.slot], token = text[end];
  int best = 0;  // size and place in one number
  for (int i = id; i < end; i += threads) {
    if (text[i] != token) continue;
    int n = 1;
    while (n < LONGEST && n <= i && text[i - n] == text[end - n]) n++;
    best = max(best, n << 24 | i);
  }
  best = simd_max(best);
  if (lane == 0) tops[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (id == 0) {
    for (int s = 1; s < sgs; s++) best = max(best, tops[s]);
    found[group] = int2(best >> 24, best & 0xffffff);
  }
}

struct Deal {
  int texts, rows;  // of this step
  int most;         // rows per text
  int length;
};

// Deals the rows out: one to each text that has not reached its limit, the others to the best guesses of all texts together.
// chances[size of the match][number of the guess]: how likely it is that this guess and all before it are right, in steps
// of 1 / LEVELS. A single thread.
[[kernel]] void deal(device const Turn* turns [[buffer(0)]], device const int* last [[buffer(1)]], device int* texts [[buffer(2)]], device const int2* found [[buffer(3)]],
                     device const uchar* chances [[buffer(4)]], device Segment* parts [[buffer(5)]], device Row* rows [[buffer(6)]], device int* tally [[buffer(7)]],
                     constant Deal& p [[buffer(8)]]) {
  int many[LEVELS + 1] = {0}, left = p.rows;
  for (int t = 0; t < p.texts; t++) {
    const Turn me = turns[t];
    const int room = me.slot < 0 ? 0 : min(p.most, me.limit - 1 - last[me.slot]);
    if (room > 0) left--;
    for (int n = 1; n < room; n++) many[chances[found[t].x * STEPS + n]]++;
  }
  for (int level = 1; level <= LEVELS; level++) tally[level] += many[level];
  int level = LEVELS;  // guesses above this level all get a row, and those on it the first `left`
  while (level > 0 && many[level] <= left) left -= many[level--];
  if (level == 0) left = 0;

  int row = 0;
  for (int t = 0; t < p.texts; t++) {
    const Turn me = turns[t];
    const int end = me.slot < 0 ? 0 : last[me.slot], room = me.slot < 0 ? 0 : min(p.most, me.limit - 1 - end);
    device int* text = texts + max(me.slot, 0) * p.length;
    int n = clamp(room, 0, 1);
    for (; n < room; n++) {
      const int chance = chances[found[t].x * STEPS + n];
      if (chance < level || chance == 0 || (chance == level && left-- <= 0)) break;
      text[end + n] = text[found[t].y + n];  // may be one that has just been guessed
      tally[0] += chance;
    }
    parts[t] = {me.slot, 0, n, end, me.base};
  }
  for (int full = 1; full >= 0; full--)  // texts with 8 rows come first, so that these start at a multiple of 8 (see attention_scan)
    for (int t = 0; t < p.texts; t++) {
      const Segment me = parts[t];
      if ((me.count == 8) != full) continue;
      parts[t].row = row;
      for (int n = 0; n < me.count; n++) rows[row++] = {me.slot, me.position + n, n};
    }
  for (; row < p.rows; row++) rows[row] = {-1, 0, 0};
}
