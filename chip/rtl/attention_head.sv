// Windowed-attention head, W=8 REs x D=8 head dim, integer-only.
//
// Numeric contract: chip/bittrue/attention.py (bit-true reference).
//   q   = (QK^T * 91 + 128) >>> 8          scale 1/sqrt(8), round-half-up
//   e   = EXP_LUT[min(8*(max-q),255)]       Q0.8 exp LUT
//   p   = (e * (65536/sum) + 128) >>> 8     Q0.8 softmax weights
//   out = round(sum p*V / 256), saturated int8
//
// This block is the part of the NRE with no other verified implementation
// (softmax + weighted sum). QKV and output projections are ordinary GEMMs and
// are covered by gemm_array.sv. Combinational on purpose: one 8-RE window is
// small, and it makes the bit-exact comparison unambiguous. The softmax
// normaliser uses a reciprocal LUT (exact floor(65536/esum)) instead of a
// variable divider, which keeps synthesis tractable and matches the pipelined
// architecture in ARCHITECTURE.md.
//
// Ports are flat because Yosys' Verilog frontend does not accept unpacked-array
// ports; element (i,j) occupies bits [(i*D+j)*8 +: 8] of each flat bus.
`timescale 1ns/1ps

module attention_head #(
    parameter int W = 8,
    parameter int D = 8,
    parameter int SCALE = 91
) (
    input  logic signed [W*D*8-1:0] q_flat,
    input  logic signed [W*D*8-1:0] k_flat,
    input  logic signed [W*D*8-1:0] v_flat,
    output logic signed [W*D*8-1:0] o_flat
);

`include "exp_lut.svh"
`include "inv_lut.svh"

logic signed [7:0] q [0:W-1][0:D-1];
logic signed [7:0] k [0:W-1][0:D-1];
logic signed [7:0] v [0:W-1][0:D-1];
logic signed [7:0] o [0:W-1][0:D-1];

always_comb
    for (int i = 0; i < W; i++)
        for (int j = 0; j < D; j++) begin
            q[i][j] = q_flat[(i*D + j)*8 +: 8];
            k[i][j] = k_flat[(i*D + j)*8 +: 8];
            v[i][j] = v_flat[(i*D + j)*8 +: 8];
        end

logic signed [31:0] dot  [0:W-1][0:W-1];
logic signed [31:0] qsc  [0:W-1][0:W-1];
logic signed [31:0] mx   [0:W-1];
logic signed [31:0] x    [0:W-1][0:W-1];
logic        [7:0]  idx  [0:W-1][0:W-1];
logic        [8:0]  e    [0:W-1][0:W-1];
logic        [11:0] esum [0:W-1];
logic        [8:0]  inv  [0:W-1];
logic        [8:0]  p    [0:W-1][0:W-1];
logic signed [31:0] rnd  [0:W-1][0:D-1];

always_comb begin
    for (int i = 0; i < W; i++) begin
        // scores for query i against every key j
        for (int j = 0; j < W; j++) begin
            dot[i][j] = 32'sd0;
            for (int t = 0; t < D; t++)
                dot[i][j] = 32'(dot[i][j] + $signed(q[i][t]) * $signed(k[j][t]));
            qsc[i][j] = (dot[i][j] * SCALE + 32'sd128) >>> 8;
        end

        // subtract the row max: x <= 0, and at least one x is exactly 0
        mx[i] = qsc[i][0];
        for (int j = 1; j < W; j++)
            if (qsc[i][j] > mx[i]) mx[i] = qsc[i][j];

        esum[i] = 12'd0;
        for (int j = 0; j < W; j++) begin
            x[i][j] = qsc[i][j] - mx[i];
            if ((-x[i][j]) >= 32)
                idx[i][j] = 8'd255;
            else
                idx[i][j] = 8'((-x[i][j]) << 3);
            e[i][j] = exp_lut(idx[i][j]);
            esum[i] = esum[i] + {3'd0, e[i][j]};
        end

        inv[i] = inv_lut(esum[i]);

        for (int j = 0; j < W; j++) begin
            logic [31:0] t;
            t = ({23'd0, e[i][j]} * inv[i] + 32'd128) >> 8;
            p[i][j] = (t > 32'd256) ? 9'd256 : t[8:0];
        end

        // weighted sum over the window, then symmetric round to int8
        for (int d = 0; d < D; d++) begin
            logic signed [31:0] a;
            a = 32'sd0;
            for (int j = 0; j < W; j++)
                a = 32'(a + $signed({24'd0, p[i][j]}) * $signed(v[j][d]));
            if (a >= 0)
                rnd[i][d] = (a + 32'sd128) >>> 8;
            else
                rnd[i][d] = -(((-a) + 32'sd128) >>> 8);
            if (rnd[i][d] > 32'sd127)  rnd[i][d] = 32'sd127;
            if (rnd[i][d] < -32'sd128) rnd[i][d] = -32'sd128;
            o[i][d] = rnd[i][d][7:0];
        end
    end
end

always_comb
    for (int i = 0; i < W; i++)
        for (int d = 0; d < D; d++)
            o_flat[(i*D + d)*8 +: 8] = o[i][d];

endmodule
