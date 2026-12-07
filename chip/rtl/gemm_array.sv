// -----------------------------------------------------------------------------
// gemm_array.sv — AERA-1 parallel MAC array (INT8 in, INT32 accumulate)
//
// M x N signed 8-bit multipliers, one K-step per cycle. Each accepted beat
// contributes an (M x 1) column of A and a (1 x N) row of B, so the array
// sustains M*N MACs/cycle in steady state -- the same throughput as a
// skew-matched systolic array without the skew registers.
//
// Contract:
//   in_ready is always 1 (one beat/cycle).
//   Drive a_vec/b_vec for K consecutive cycles with in_valid=1, last_k on the
//   final beat. out_valid pulses for one cycle and c_vec holds the result.
//
// Layout (little-endian by index):
//   a_vec[i*DW +: DW]       = A[i, k]
//   b_vec[j*DW +: DW]       = B[k, j]
//   c_vec[(i*N+j)*AW +: AW] = sum_k A[i,k] * B[k,j]
// -----------------------------------------------------------------------------
`timescale 1ns/1ps
module gemm_array #(
  parameter int M  = 8,
  parameter int N  = 8,
  parameter int K  = 32,
  parameter int DW = 8,
  parameter int AW = 32
) (
  input  logic                clk,
  input  logic                rst_n,
  input  logic                in_valid,
  output logic                in_ready,
  input  logic [M*DW-1:0]     a_vec,
  input  logic [N*DW-1:0]     b_vec,
  input  logic                last_k,
  output logic                out_valid,
  output logic [M*N*AW-1:0]   c_vec
);

  assign in_ready = 1'b1;

  // K is the number of beats per tile. The array is stream-fed, so K is an
  // interface contract rather than internal logic — assert it at elaboration.
  initial begin
    if (K < 1 || M < 1 || N < 1) $fatal(1, "gemm_array: M, N, K must all be >= 1");
  end

  logic signed [AW-1:0] acc_q [M][N];
  logic signed [AW-1:0] acc_n [M][N];
  logic signed [AW-1:0] c_q   [M][N];

  // One combinational MAC plane: 64 multipliers, 64 adders.
  always_comb begin
    for (int i = 0; i < M; i++) begin
      for (int j = 0; j < N; j++) begin
        acc_n[i][j] = acc_q[i][j]
                    + $signed(a_vec[i*DW +: DW]) * $signed(b_vec[j*DW +: DW]);
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) acc_q[i][j] <= '0;
      out_valid <= 1'b0;
    end else begin
      out_valid <= in_valid & last_k;
      if (in_valid) begin
        for (int i = 0; i < M; i++) begin
          for (int j = 0; j < N; j++) begin
            if (last_k) begin
              acc_q[i][j] <= '0;       // self-clear for the next frame
              c_q[i][j]   <= acc_n[i][j];
            end else begin
              acc_q[i][j] <= acc_n[i][j];
            end
          end
        end
      end
    end
  end

  always_comb begin
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++)
        c_vec[(i*N+j)*AW +: AW] = c_q[i][j];
  end

endmodule
