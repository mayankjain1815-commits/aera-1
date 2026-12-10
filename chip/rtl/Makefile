VERILATOR ?= verilator
# Absolute interpreter path: recipes cd into ../bittrue, and CI has no .venv.
# Never run abspath on a bare command name like python3 - that makes a path.
PY        := $(shell test -x ../../.venv/bin/python && echo $(abspath ../../.venv/bin/python) || command -v python3)
OG        := obj_gemm
OC        := obj_cosim
OQ        := obj_requant
OF        := obj_fp8mul
OA        := obj_attention
OS        := obj_attention_serial
OL        := obj_attention_lanes
OT        := obj_attention_lanes_ts

.PHONY: all sim sim-requant sim-fp8mul sim-attention sim-attention-serial sim-attention-lanes sim-attention-lanes-ts cosim lint clean

all: sim sim-requant sim-fp8mul sim-attention sim-attention-serial sim-attention-lanes sim-attention-lanes-ts cosim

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
	cd ../bittrue && $(PY) cosim.py

# --- FP8 E4M3 multiplier, exhaustive ---------------------------------------
$(OF)/Vfp8_mul: fp8_mul.sv tb_fp8_mul.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module fp8_mul -Mdir $(OF) fp8_mul.sv tb_fp8_mul.cpp

sim-fp8mul: $(OF)/Vfp8_mul fp8_mul_vectors.bin
	./$(OF)/Vfp8_mul fp8_mul_vectors.bin

fp8_mul_vectors.bin: ../bittrue/gen_fp8_mul_vectors.py ../bittrue/fp8.py
	cd ../bittrue && $(PY) gen_fp8_mul_vectors.py

# --- windowed attention head, bit-exact --------------------------------------
$(OA)/Vattention_head: attention_head.sv exp_lut.svh inv_lut.svh tb_attention.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module attention_head -Mdir $(OA) attention_head.sv tb_attention.cpp

sim-attention: $(OA)/Vattention_head attention_vectors.bin
	./$(OA)/Vattention_head attention_vectors.bin

attention_vectors.bin: ../bittrue/attention.py
	cd ../bittrue && $(PY) attention.py --gen 20000 $(abspath ../rtl/attention_vectors.bin)

# --- serialized attention tile, bit-exact -----------------------------------
$(OS)/Vattention_serial: attention_serial.sv exp_lut.svh inv_lut.svh tb_attention_serial.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module attention_serial -Mdir $(OS) attention_serial.sv tb_attention_serial.cpp

sim-attention-serial: $(OS)/Vattention_serial attention_vectors.bin
	./$(OS)/Vattention_serial attention_vectors.bin

# --- lane-parallel attention tile, bit-exact --------------------------------
$(OL)/Vattention_lanes: attention_lanes.sv exp_lut.svh inv_lut.svh tb_attention_lanes.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module attention_lanes -Mdir $(OL) attention_lanes.sv tb_attention_lanes.cpp

sim-attention-lanes: $(OL)/Vattention_lanes attention_vectors.bin
	./$(OL)/Vattention_lanes attention_vectors.bin

# --- lane-parallel attention tile, LUT-time-shared, bit-exact ---------------
$(OT)/Vattention_lanes_ts: attention_lanes_ts.sv exp_lut.svh inv_lut.svh tb_attention_lanes_ts.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module attention_lanes_ts -Mdir $(OT) attention_lanes_ts.sv tb_attention_lanes_ts.cpp

sim-attention-lanes-ts: $(OT)/Vattention_lanes_ts attention_vectors.bin
	./$(OT)/Vattention_lanes_ts attention_vectors.bin

exp_lut.svh: ../bittrue/attention.py
	cd ../bittrue && $(PY) attention.py --emit-lut $(abspath exp_lut.svh)

inv_lut.svh: ../bittrue/attention.py
	cd ../bittrue && $(PY) attention.py --emit-inv-lut $(abspath inv_lut.svh)

# --- requant ----------------------------------------------------------------
$(OQ)/Vrequant: requant.sv tb_requant.cpp
	$(VERILATOR) --cc --exe --build -j 0 -Wall -Wno-fatal \
		--top-module requant -Mdir $(OQ) requant.sv tb_requant.cpp

sim-requant: $(OQ)/Vrequant
	./$(OQ)/Vrequant 200000

lint: gemm_array.sv requant.sv fp8_mul.sv attention_head.sv attention_serial.sv attention_lanes.sv attention_lanes_ts.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module gemm_array gemm_array.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module requant requant.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module fp8_mul fp8_mul.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module attention_head attention_head.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module attention_serial attention_serial.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module attention_lanes attention_lanes.sv
	$(VERILATOR) --lint-only -Wall -Wno-fatal --top-module attention_lanes_ts attention_lanes_ts.sv

clean:
	rm -rf $(OG) $(OC) $(OQ) $(OF) $(OA) $(OS) $(OL) $(OT) attention_vectors.bin
