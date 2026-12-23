// Shared by all kernels: the memory layout and small helpers.
//
// Layout "tiled": activations are stored as 8x8 tiles, in the order in which the 32 threads of a SIMD group read them,
// so one SIMD group loads a tile as 128 neighbouring bytes. Rows are tokens, columns are channels:
//   [row / 8][column / 8][64 values]
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

typedef simdgroup_matrix<float, 8, 8> mat;

// The two values of an 8x8 register matrix that this thread holds.
inline thread float2& mine(thread mat& m) { return reinterpret_cast<thread float2&>(m.thread_elements()); }

// Which two they are: x = first column, y = row, for thread `lane` of its SIMD group.
inline ushort2 spot(ushort lane) {
  const ushort q = lane / 4;
  return ushort2((q & 2) * 2 + (lane % 2) * 2, (q & 4) + ((lane / 2) % 4));
}

// Position of (row, column) inside a tile, and inside a whole tiled array with `tiles` tiles per row.
inline uint cell(uint r, uint c) { return (r & 4) << 3 | (c & 4) << 2 | (r & 3) << 2 | (c & 3); }
inline uint tiled(uint r, uint c, uint tiles) { return ((r / 8) * tiles + c / 8) * 64 + cell(r, c); }

// The thread that holds (row, column) of an 8x8 register matrix, together with the column next to it.
inline ushort holder(ushort r, ushort c) { return cell(r, c) / 2; }

// Swaps the rows and columns of a register matrix.
inline mat flip(mat m, ushort lane) {
  const ushort2 at = spot(lane);
  const float2 v = mine(m);
  mat out;
  mine(out) = float2(simd_shuffle(v, holder(at.x, at.y))[at.y & 1], simd_shuffle(v, holder(at.x + 1, at.y))[at.y & 1]);
  return out;
}

// What a pass over the network works on. Every row of the activations is one token.
struct Row {
  int slot, position;  // where its history lives (-1: an empty row), and its place in the text
  int base;            // the recurrent state of the slot was last complete after this many tokens
};
// How the next token of a text is chosen.
struct Choice {
  float heat;      // temperature; 0 takes the best token
  float top_p;     // keep the likeliest tokens until they add up to this share
  int top_k;       // of at most this many tokens (up to 64); 0: of all
  float penalty;   // taken off the score of every token that the text already contains
  uint2 seed;
  int forced;      // before this position the next token is already given and is not replaced
  int unused;
};
// A run of neighbouring rows that belong to one text. It starts at a multiple of 8 rows.
struct Segment {
  int slot, row, count, position, base;
};

inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float2 silu(float2 x) { return x / (1.0f + exp(-x)); }
inline float bf16(ushort bits) { return as_type<float>(uint(bits) << 16); }

// The list of texts that the next writing steps go on with.
[[kernel]] void set_rows(device const Row* from [[buffer(0)]], device Row* to [[buffer(1)]], uint id [[thread_position_in_grid]]) { to[id] = from[id]; }

// Copies whole items of an array onto others: pairs = (from, to), size = 16-byte units per item.
[[kernel]] void copy(device uint4* items [[buffer(0)]], device const int2* pairs [[buffer(1)]], constant int& size [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
  items[ulong(pairs[id.y].y) * size + id.x] = items[ulong(pairs[id.y].x) * size + id.x];
}
