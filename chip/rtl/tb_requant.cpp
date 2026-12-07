// Verilator testbench: bit-exact check of requant against a C++ integer model.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "Vrequant.h"
#include "verilated.h"

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 88172645463325252ULL) {}
  uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)s; }
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  auto* dut = new Vrequant;
  const int trials = (argc > 1) ? atoi(argv[1]) : 200000;
  Rng rng(0xD1B54A32D192ED03ULL);
  long long mism = 0, sat_count = 0;

  for (int t = 0; t < trials; t++) {
    // Mix of full-range and near-boundary values, plus shifts 0..23.
    int32_t x;
    switch (t % 4) {
      case 0: x = (int32_t)rng.next(); break;
      case 1: x = (int32_t)(rng.next() & 0x3FFFF); break;
      case 2: x = (int32_t)(rng.next() % 1024) - 512; break;
      default: x = (int32_t)((int64_t)rng.next() - 0x80000000LL); break;
    }
    uint32_t shift = rng.next() % 24;

    // reference
    int32_t ref; bool ref_sat = false;
    if (shift == 0) {
      ref = (int8_t)(x & 0xFF);
    } else {
      int32_t rnd = (int32_t)(1u << (shift - 1));
      int32_t sh = (int32_t)(((int64_t)x + rnd) >> shift);   // arithmetic shift
      if (sh > 127) { ref = 127; ref_sat = true; }
      else if (sh < -128) { ref = -128; ref_sat = true; }
      else ref = (int8_t)sh;
    }

    dut->x = (uint32_t)x;
    dut->shift = shift;
    dut->eval();

    int8_t got = (int8_t)(dut->y & 0xFF);
    if (got != ref || (bool)dut->sat != ref_sat) {
      if (mism < 5)
        fprintf(stderr, "t %d x %d shift %u: got %d sat %d, ref %d sat %d\n",
                t, x, shift, got, (int)dut->sat, ref, (int)ref_sat);
      mism++;
    }
    if (ref_sat) sat_count++;
  }
  printf("checked %d values, %lld mismatches, %lld saturating\n",
         trials, mism, sat_count);
  delete dut;
  return mism ? 1 : 0;
}
