// Verilator testbench: replay real model vectors (chip/bittrue/cosim.py) through
// the MAC array and compare every INT32 result bit-for-bit.
//
// File format (little-endian, written by cosim.py):
//   uint32 ncases
//   per case: int8 A[8*32], int8 B[32*8], int32 C[64]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "Vgemm_array.h"
#include "verilated.h"

static constexpr int M = 8, N = 8, K = 32;

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  const char* path = (argc > 1) ? argv[1] : "cosim_vectors.bin";
  FILE* f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }

  uint32_t ncases = 0;
  if (fread(&ncases, sizeof(ncases), 1, f) != 1) { fprintf(stderr, "empty file\n"); return 2; }

  auto* dut = new Vgemm_array;
  std::vector<int8_t> A((size_t)M * K), B((size_t)K * N);
  std::vector<int32_t> C((size_t)M * N);

  long long mismatches = 0;

  for (uint32_t t = 0; t < ncases; t++) {
    if (fread(A.data(), 1, A.size(), f) != A.size() ||
        fread(B.data(), 1, B.size(), f) != B.size() ||
        fread(C.data(), sizeof(int32_t), C.size(), f) != C.size()) {
      fprintf(stderr, "truncated file at case %u\n", t); return 2;
    }

    dut->rst_n = 0; dut->in_valid = 0; dut->last_k = 0;
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    dut->rst_n = 1; dut->eval();

    bool got = false;
    for (int k = 0; k < K; k++) {
      uint64_t av = 0, bv = 0;
      for (int i = 0; i < M; i++) av |= (uint64_t)(uint8_t)A[i * K + k] << (8 * i);
      for (int j = 0; j < N; j++) bv |= (uint64_t)(uint8_t)B[k * N + j] << (8 * j);
      dut->in_valid = 1;
      dut->last_k = (k == K - 1);
      dut->a_vec = av;
      dut->b_vec = bv;
      dut->clk = 0; dut->eval();
      dut->clk = 1; dut->eval();
      if (dut->out_valid) got = true;
    }
    dut->in_valid = 0; dut->last_k = 0; dut->eval();
    if (!got) { fprintf(stderr, "case %u: out_valid never asserted\n", t); return 1; }

    for (int idx = 0; idx < M * N; idx++) {
      int32_t v = (int32_t)dut->c_vec[idx];
      if (v != C[idx]) {
        if (mismatches < 5)
          fprintf(stderr, "case %u idx %d: got %d ref %d\n", t, idx, v, C[idx]);
        mismatches++;
      }
    }
  }
  fclose(f);
  printf("replayed %u real-weight GEMM cases (%lld MACs), %lld mismatches\n",
         ncases, (long long)ncases * M * N * K, mismatches);
  delete dut;
  return mismatches ? 1 : 0;
}
