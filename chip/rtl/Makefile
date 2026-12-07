VERILATOR ?= verilator
PY        := $(shell test -x ../../.venv/bin/python && echo ../../.venv/bin/python || echo python3)
OG        := obj_gemm
OC        := obj_cosim
OQ        := obj_requant
OF        := obj_fp8mul

.PHONY: all sim sim-requant sim-fp8mul cosim lint clean

all: sim sim-requant sim-fp8mul cosim

# --- MAC array, random INT8 ---------------------------------------------------
$(OG)/Vgemm_array: gemm_array.sv tb_gemm.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module gemm_array -Mdir $(OG) gemm_array.sv tb_gemm.cpp

sim: $(OG)/Vgemm_array
	./$(OG)/Vgemm_array 2000

# --- MAC array, real trained weights (gate G4) --------------------------------
$(OC)/Vgemm_array: gemm_array.sv tb_cosim.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module gemm_array -Mdir $(OC) gemm_array.sv tb_cosim.cpp

cosim: $(OC)/Vgemm_array cosim_vectors.bin
	./$(OC)/Vgemm_array ../bittrue/cosim_vectors.bin

cosim_vectors.bin: ../bittrue/cosim.py
	cd ../bittrue && $(abspath $(PY)) cosim.py

# --- FP8 E4M3 multiplier, exhaustive ---------------------------------------
$(OF)/Vfp8_mul: fp8_mul.sv tb_fp8_mul.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module fp8_mul -Mdir $(OF) fp8_mul.sv tb_fp8_mul.cpp

sim-fp8mul: $(OF)/Vfp8_mul fp8_mul_vectors.bin
	./$(OF)/Vfp8_mul fp8_mul_vectors.bin

fp8_mul_vectors.bin: ../bittrue/gen_fp8_mul_vectors.py ../bittrue/fp8.py
	cd ../bittrue && $(abspath $(PY)) gen_fp8_mul_vectors.py

# --- requant ----------------------------------------------------------------
$(OQ)/Vrequant: requant.sv tb_requant.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module requant -Mdir $(OQ) requant.sv tb_requant.cpp

sim-requant: $(OQ)/Vrequant
	./$(OQ)/Vrequant 200000

lint: gemm_array.sv requant.sv fp8_mul.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module gemm_array gemm_array.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module requant requant.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module fp8_mul fp8_mul.sv

clean:
	rm -rf $(OG) $(OC) $(OQ) $(OF)
