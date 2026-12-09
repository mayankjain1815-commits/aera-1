// Lane-parallel windowed-attention tile, W=8 REs, D=8.
//
// One lane per query: all eight queries advance together, so the softmax
// bookkeeping (max, exp, reciprocal, p) is per-row and fully parallel, and each
// cycle retires one key column or one output column across all rows.
//
// Same numeric contract as attention_head.sv / attention_serial.sv /
// chip/bittrue/attention.py:
//   q   = (QK^T * 91 + 128) >>> 8
//   e   = EXP_LUT[min(8*(max-q),255)]
//   p   = (e * (65536/sum) + 128) >>> 8, clamped to 256
//   out = symmetric round(sum p*V / 256), saturated int8
//
// It is bit-exact against the same 20,016 vectors as the other two RTL forms.
// The 8x8 multiplier bank is shared between the score phase and the weighted
// sum phase (they never overlap), so there are 64 multipliers, not 128.
//
// Ports are flat (Yosys does not accept unpacked-array ports); element (i,j)
// occupies bits [(i*D+j)*8 +: 8].
`timescale 1ns/1ps

module attention_lanes #(
    parameter int W = 8,
    parameter int D = 8,
    parameter int SCALE = 91
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    start,
    input  logic signed [W*D*8-1:0] q_flat,
    input  logic signed [W*D*8-1:0] k_flat,
    input  logic signed [W*D*8-1:0] v_flat,
    output logic signed [W*D*8-1:0] o_flat,
    output logic                    done
);

`include "exp_lut.svh"
`include "inv_lut.svh"

localparam int IW = $clog2(W);
localparam int ID = $clog2(D);

typedef enum logic [3:0] {
    S_IDLE  = 4'd0,
    S_LOAD  = 4'd1,
    S_SCORE = 4'd2,
    S_MAX   = 4'd3,
    S_EXP   = 4'd4,
    S_INV   = 4'd5,
    S_P     = 4'd6,
    S_OUT   = 4'd7,
    S_DONE  = 4'd8
} state_t;

state_t state;

logic signed [7:0]  q_r [0:W-1][0:D-1];
logic signed [7:0]  k_r [0:W-1][0:D-1];
logic signed [7:0]  v_r [0:W-1][0:D-1];
logic signed [7:0]  o_r [0:W-1][0:D-1];

logic [IW-1:0] j;      // key index during S_SCORE
logic [ID-1:0] d;      // output dimension during S_OUT

logic signed [31:0] qsc [0:W-1][0:W-1];
logic signed [31:0] mx  [0:W-1];
logic        [8:0]  e   [0:W-1][0:W-1];
logic        [11:0] esum [0:W-1];
logic        [8:0]  inv [0:W-1];
logic        [8:0]  p   [0:W-1][0:W-1];

// ---- shared 8x8 multiplier bank, remapped per phase ------------------------
// SCORE: lane (i,x) multiplies Q[i][x] by K[j][x]  -> row dot product
// OUT:   lane (i,x) multiplies P[i][x] by V[x][d]  -> output column d
logic signed [9:0]  ma [0:W-1][0:W-1];
logic signed [7:0]  mb [0:W-1][0:W-1];
logic signed [20:0] prod [0:W-1][0:W-1];
logic signed [20:0] rowsum [0:W-1];

always_comb begin
    for (int i = 0; i < W; i++)
        for (int x = 0; x < W; x++) begin
            if (state == S_SCORE) begin
                ma[i][x] = {{2{q_r[i][x][7]}}, q_r[i][x]};
                mb[i][x] = k_r[j][x];
            end else begin
                ma[i][x] = $signed({1'b0, p[i][x]});
                mb[i][x] = v_r[x][d];
            end
            prod[i][x] = ma[i][x] * mb[i][x];
        end
    for (int i = 0; i < W; i++) begin
        rowsum[i] = 21'sd0;
        for (int x = 0; x < W; x++)
            rowsum[i] = rowsum[i] + prod[i][x];
    end
end

// ------------------------------------------------------------------ helpers
function automatic logic [7:0] exp_idx(input logic signed [31:0] x);
    logic signed [31:0] nx;
    nx = -x;
    if (nx >= 32) exp_idx = 8'd255;
    else          exp_idx = 8'(nx << 3);
endfunction

function automatic logic signed [31:0] round_sym8(input logic signed [31:0] a);
    if (a >= 0) round_sym8 = (a + 32'sd128) >>> 8;
    else        round_sym8 = -(((-a) + 32'sd128) >>> 8);
endfunction

// ------------------------------------------------------------------ outputs
always_comb begin
    for (int ii = 0; ii < W; ii++)
        for (int dd = 0; dd < D; dd++)
            o_flat[(ii*D + dd)*8 +: 8] = o_r[ii][dd];
end

// ------------------------------------------------------------------ temporaries
logic signed [31:0] mx_tmp   [0:W-1];
logic        [11:0] sum_tmp  [0:W-1];
logic        [8:0]  e_tmp;
logic signed [31:0] p_tmp;
logic signed [31:0] out_tmp;

// ------------------------------------------------------------------ FSM
/* verilator lint_off BLKSEQ */
always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        state <= S_IDLE;
        done  <= 1'b0;
        j <= '0; d <= '0;
        for (int ii = 0; ii < W; ii++) begin
            mx[ii]   <= '0;
            esum[ii] <= '0;
            inv[ii]  <= '0;
        end
    end else begin
        done <= 1'b0;

        case (state)
        S_IDLE: begin
            if (start) state <= S_LOAD;
        end

        S_LOAD: begin
            for (int ii = 0; ii < W; ii++)
                for (int tt = 0; tt < D; tt++) begin
                    k_r[ii][tt] <= k_flat[(ii*D + tt)*8 +: 8];
                    v_r[ii][tt] <= v_flat[(ii*D + tt)*8 +: 8];
                    q_r[ii][tt] <= q_flat[(ii*D + tt)*8 +: 8];
                end
            j <= '0; d <= '0;
            state <= S_SCORE;
        end

        // one key column per cycle: qsc[i][j] for all eight rows in parallel
        S_SCORE: begin
            for (int ii = 0; ii < W; ii++)
                qsc[ii][j] <= (rowsum[ii] * SCALE + 32'sd128) >>> 8;
            if (j == IW'(W-1)) begin
                j <= '0;
                state <= S_MAX;
            end else begin
                j <= j + 1'b1;
            end
        end

        S_MAX: begin
            for (int ii = 0; ii < W; ii++) begin
                mx_tmp[ii] = qsc[ii][0];
                for (int jj = 1; jj < W; jj++)
                    if (qsc[ii][jj] > mx_tmp[ii]) mx_tmp[ii] = qsc[ii][jj];
                mx[ii] <= mx_tmp[ii];
            end
            state <= S_EXP;
        end

        S_EXP: begin
            for (int ii = 0; ii < W; ii++) begin
                sum_tmp[ii] = 12'd0;
                for (int jj = 0; jj < W; jj++) begin
                    e_tmp = exp_lut(exp_idx(qsc[ii][jj] - mx[ii]));
                    e[ii][jj] <= e_tmp;
                    sum_tmp[ii] = sum_tmp[ii] + {3'd0, e_tmp};
                end
                esum[ii] <= sum_tmp[ii];
            end
            state <= S_INV;
        end

        S_INV: begin
            for (int ii = 0; ii < W; ii++)
                inv[ii] <= inv_lut(esum[ii]);
            state <= S_P;
        end

        S_P: begin
            for (int ii = 0; ii < W; ii++)
                for (int jj = 0; jj < W; jj++) begin
                    p_tmp = ({23'd0, e[ii][jj]} * {23'd0, inv[ii]} + 32'd128) >> 8;
                    p[ii][jj] <= (p_tmp > 32'd256) ? 9'd256 : p_tmp[8:0];
                end
            d <= '0;
            state <= S_OUT;
        end

        // one output column per cycle: o[i][d] for all eight rows in parallel
        S_OUT: begin
            for (int ii = 0; ii < W; ii++) begin
                out_tmp = round_sym8(32'(rowsum[ii]));
                if (out_tmp > 32'sd127)  out_tmp = 32'sd127;
                if (out_tmp < -32'sd128) out_tmp = -32'sd128;
                o_r[ii][d] <= out_tmp[7:0];
            end
            if (d == ID'(D-1)) begin
                d <= '0;
                state <= S_DONE;
            end else begin
                d <= d + 1'b1;
            end
        end

        S_DONE: begin
            done  <= 1'b1;
            state <= S_IDLE;
        end

        default: state <= S_IDLE;
        endcase
    end
end
/* verilator lint_on BLKSEQ */

endmodule
