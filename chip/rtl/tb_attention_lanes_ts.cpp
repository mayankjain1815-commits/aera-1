// Bit-exact check of attention_lanes_ts.sv against chip/bittrue/attention.py.
// Same vector format as tb_attention.cpp:
//   uint32 ncases, then per case 64B q, 64B k, 64B v, 64B expected out.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <verilated.h>
#include "Vattention_lanes_ts.h"

static constexpr int W = 8, D = 8;
static constexpr int WORDS = W * D * 8 / 32;   // 16 x 32-bit words

static inline void put_byte(VlWide<WORDS>& w, int k, unsigned char val) {
    int bit = k * 8;
    int wi = bit / 32, sh = bit % 32;
    uint32_t mask = 0xFFu << sh;
    w[wi] = (w[wi] & ~mask) | ((uint32_t)val << sh);
}

static inline int get_byte(const VlWide<WORDS>& w, int k) {
    int bit = k * 8;
    return (int)((w[bit / 32] >> (bit % 32)) & 0xFFu);
}

static void tick(Vattention_lanes_ts* t) {
    t->clk = 0; t->eval();
    t->clk = 1; t->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vattention_lanes_ts* t = new Vattention_lanes_ts;

    const char* path = (argc > 1) ? argv[1] : "attention_vectors.bin";
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }

    uint32_t ncases = 0;
    if (fread(&ncases, sizeof(ncases), 1, f) != 1) {
        fprintf(stderr, "short header\n"); return 1;
    }

    // reset
    t->rst_n = 0; t->start = 0; t->clk = 0; t->eval();
    tick(t); tick(t);
    t->rst_n = 1; tick(t);

    unsigned char buf[256];
    long bad = 0;
    int max_cycles = 0;
    for (uint32_t c = 0; c < ncases; c++) {
        if (fread(buf, 1, sizeof(buf), f) != sizeof(buf)) {
            fprintf(stderr, "short case %u\n", c); return 1;
        }
        for (int i = 0; i < W; i++)
            for (int j = 0; j < D; j++) {
                int k = i * D + j;
                put_byte(t->q_flat, k, buf[0   + k]);
                put_byte(t->k_flat, k, buf[64  + k]);
                put_byte(t->v_flat, k, buf[128 + k]);
            }
        t->start = 1; tick(t);
        t->start = 0;

        int cyc = 0;
        while (!t->done && cyc < 5000) { tick(t); cyc++; }
        if (cyc > max_cycles) max_cycles = cyc;
        if (cyc >= 5000) {
            printf("TIMEOUT case=%u\n", c);
            bad++; break;
        }
        // done is high at the end of the tick that entered S_DONE; o_r is valid
        for (int i = 0; i < W; i++)
            for (int j = 0; j < D; j++) {
                int k = i * D + j;
                int got = (int)(int8_t)get_byte(t->o_flat, k);
                int want = (int)(int8_t)buf[192 + k];
                if (got != want) {
                    if (bad < 8)
                        printf("MISMATCH case=%u i=%d j=%d got=%d want=%d\n",
                               c, i, j, got, want);
                    bad++;
                }
            }
        tick(t);   // leave S_DONE
    }
    fclose(f);
    printf("checked %u LUT-time-shared windows (%ld outputs), %ld mismatches, max %d cycles\n",
           ncases, (long)ncases * W * D, bad, max_cycles);
    delete t;
    return bad ? 1 : 0;
}
