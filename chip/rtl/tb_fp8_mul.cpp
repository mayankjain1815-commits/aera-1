// Exhaustive check of fp8_mul against the Python reference.
// Reads fp8_mul_vectors.bin: uint8 a, uint8 b, uint8 y_expected.
#include <cstdio>
#include <cstdlib>
#include <verilated.h>
#include "Vfp8_mul.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vfp8_mul* t = new Vfp8_mul;

    const char* path = (argc > 1) ? argv[1] : "fp8_mul_vectors.bin";
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }

    unsigned char v[3];
    long n = 0, bad = 0;
    while (fread(v, 1, 3, f) == 3) {
        t->a = v[0];
        t->b = v[1];
        t->eval();
        unsigned char got = (unsigned char)t->y;
        if (got != v[2]) {
            if (bad < 10)
                printf("MISMATCH a=%02x b=%02x got=%02x want=%02x\n",
                       v[0], v[1], got, v[2]);
            bad++;
        }
        n++;
    }
    fclose(f);
    printf("checked %ld E4M3 products, %ld mismatches\n", n, bad);
    delete t;
    return bad ? 1 : 0;
}
