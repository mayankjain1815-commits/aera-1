// Verilator testbench: bit-exact check of gemm_array against an int32 reference.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "Vgemm_array.h"
#include "verilated.h"

static constexpr int M = 8, N = 8, K = 32, DW = 8, AW = 32;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 88172645463325252ULL) {}
  uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)s; }
  int8_t i8() { return (int8_t)(next() & 0xFF); }
};

// Pack M bytes (little-endian by index) into the 64-bit a_vec bus.
static uint64_t pack_bytes(const std::vector<int8_t>& v, int stride, int k, int n) {
  uint64_t w = 0;
  for (int i = 0; i < n; i++)
    w |= (uint64_t)(uint8_t)v[i * stride + k] << (8 * i);
  return w;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  auto* dut = new Vgemm_array;

  const int trials = (argc > 1) ? atoi(argv[1]) : 2000;
  Rng rng(0x9E3779B97F4A7C15ULL);
  long long mismatches = 0;

  std::vector<int8_t> A((size_t)M * K), B((size_t)K * N);
  std::vector<int32_t> ref((size_t)M * N);

  for (int t = 0; t < trials; t++) {
    for (auto& x : A) x = rng.i8();
    for (auto& x : B) x = rng.i8();
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        int32_t acc = 0;
        for (int k = 0; k < K; k++) acc += (int32_t)A[i * K + k] * B[k * N + j];
        ref[i * N + j] = acc;
      }

    dut->rst_n = 0; dut->in_valid = 0; dut->last_k = 0;
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    dut->rst_n = 1; dut->eval();

    bool got = false;
    for (int k = 0; k < K; k++) {
      dut->in_valid = 1;
      dut->last_k = (k == K - 1);
      dut->a_vec = pack_bytes(A, K, k, M);
      // b_vec holds column k of B: B[k*N + j]
      uint64_t bv = 0;
      for (int j = 0; j < N; j++) bv |= (uint64_t)(uint8_t)B[k * N + j] << (8 * j);
      dut->b_vec = bv;

      dut->clk = 0; dut->eval();
      dut->clk = 1; dut->eval();
      if (dut->out_valid) got = true;
    }
    dut->in_valid = 0; dut->last_k = 0; dut->eval();

    if (!got) { fprintf(stderr, "trial %d: out_valid never asserted\n", t); return 1; }

    for (int idx = 0; idx < M * N; idx++) {
      int32_t got_v = (int32_t)dut->c_vec[idx];   // AW == 32 -> one word each
      if (got_v != ref[idx]) {
        if (mismatches < 5)
          fprintf(stderr, "trial %d idx %d: got %d ref %d\n", t, idx, got_v, ref[idx]);
        mismatches++;
      }
    }
  }

  printf("checked %d trials (%d MACs), %lld mismatches\n",
         trials, trials * M * N * K, mismatches);
  delete dut;
  return mismatches ? 1 : 0;
}
