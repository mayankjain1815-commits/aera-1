// Serialized (one query at a time) windowed-attention tile, W=8 REs, D=8.
//
// Same numeric contract as attention_head.sv / chip/bittrue/attention.py:
//   q   = (QK^T * 91 + 128) >>> 8
//   e   = EXP_LUT[min(8*(max-q),255)]
//   p   = (e * (65536/sum) + 128) >>> 8, clamped to 256
//   out = symmetric round(sum p*V / 256), saturated int8
//
// attention_head.sv is the fully parallel reference (all 8 queries at once).
// This module is the synthesizable microarchitecture: one 8-lane dot product,
// one 8-lane weighted sum, and one MAC per lane, reused across queries. It is
// the block the area budget in ARCHITECTURE.md assumes.
//
// Ports are flat (Yosys does not accept unpacked-array ports); element (i,j)
// occupies bits [(i*D+j)*8 +: 8].
`timescale 1ns/1ps

module attention_serial #(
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
    S_NEXT  = 4'd8,
    S_DONE  = 4'd9
} state_t;

state_t state;

logic signed [7:0]  q_r [0:D-1];
logic signed [7:0]  k_r [0:W-1][0:D-1];
logic signed [7:0]  v_r [0:W-1][0:D-1];
logic signed [7:0]  o_r [0:W-1][0:D-1];

logic [IW-1:0] i;      // query index
logic [IW-1:0] j;      // key index
logic [ID-1:0] t;      // dot-product dimension
logic [ID-1:0] d;      // output dimension

logic signed [31:0] acc;
logic signed [31:0] qsc [0:W-1];
logic signed [31:0] mx;
logic        [8:0]  e   [0:W-1];
logic        [11:0] esum;
logic        [8:0]  inv;
logic        [8:0]  p   [0:W-1];

logic signed [31:0] out_tmp;
logic signed [31:0] rnd_tmp;
logic signed [31:0] mx_tmp;
logic signed [31:0] dot_tmp;
logic signed [31:0] outsum_tmp;
logic        [11:0] sum_tmp;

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

// ------------------------------------------------------------------ FSM
/* verilator lint_off BLKSEQ */
always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        state <= S_IDLE;
        done  <= 1'b0;
        i <= '0; j <= '0; t <= '0; d <= '0;
        acc <= '0; mx <= '0; esum <= '0; inv <= '0;
    end else begin
        done <= 1'b0;

        case (state)
        S_IDLE: begin
            if (start) state <= S_LOAD;
        end

        S_LOAD: begin
            for (int jj = 0; jj < W; jj++)
                for (int tt = 0; tt < D; tt++) begin
                    k_r[jj][tt] <= k_flat[(jj*D + tt)*8 +: 8];
                    v_r[jj][tt] <= v_flat[(jj*D + tt)*8 +: 8];
                end
            for (int tt = 0; tt < D; tt++)
                q_r[tt] <= q_flat[tt*8 +: 8];
            i <= '0; j <= '0; t <= '0; d <= '0;
            acc <= '0; esum <= '0;
            state <= S_SCORE;
        end

        // one score per inner loop: acc += q_r[t] * k_r[j][t]
        S_SCORE: begin
            dot_tmp = 32'(acc + $signed(q_r[t]) * $signed(k_r[j][t]));
            acc <= dot_tmp;
            if (t == ID'(D-1)) begin
                qsc[j] <= (dot_tmp * SCALE + 32'sd128) >>> 8;
                acc <= '0;
                t <= '0;
                if (j == IW'(W-1)) begin
                    j <= '0;
                    state <= S_MAX;
                end else begin
                    j <= j + 1'b1;
                end
            end else begin
                t <= t + 1'b1;
            end
        end

        S_MAX: begin
            mx_tmp = qsc[0];
            for (int jj = 1; jj < W; jj++)
                if (qsc[jj] > mx_tmp) mx_tmp = qsc[jj];
            mx <= mx_tmp;
            state <= S_EXP;
        end

        S_EXP: begin
            sum_tmp = 12'd0;
            for (int jj = 0; jj < W; jj++) begin
                e[jj] <= exp_lut(exp_idx(qsc[jj] - mx));
                sum_tmp = sum_tmp + {3'd0, exp_lut(exp_idx(qsc[jj] - mx))};
            end
            esum <= sum_tmp;
            state <= S_INV;
        end

        S_INV: begin
            inv <= inv_lut(esum);
            state <= S_P;
        end

        S_P: begin
            for (int jj = 0; jj < W; jj++) begin
                out_tmp = ({23'd0, e[jj]} * {23'd0, inv} + 32'd128) >> 8;
                p[jj] <= (out_tmp > 32'd256) ? 9'd256 : out_tmp[8:0];
            end
            j <= '0;
            d <= '0;
            acc <= '0;
            state <= S_OUT;
        end

        // one output element per inner loop: acc += p[j] * v_r[j][d]
        S_OUT: begin
            outsum_tmp = 32'(acc + $signed({24'd0, p[j]}) * $signed(v_r[j][d]));
            acc <= outsum_tmp;
            if (j == IW'(W-1)) begin
                rnd_tmp = round_sym8(outsum_tmp);
                if (rnd_tmp > 32'sd127)  rnd_tmp = 32'sd127;
                if (rnd_tmp < -32'sd128) rnd_tmp = -32'sd128;
                o_r[i][d] <= rnd_tmp[7:0];
                acc <= '0;
                j <= '0;
                if (d == ID'(D-1)) begin
                    d <= '0;
                    state <= S_NEXT;
                end else begin
                    d <= d + 1'b1;
                end
            end else begin
                j <= j + 1'b1;
            end
        end

        S_NEXT: begin
            if (i == IW'(W-1)) begin
                state <= S_DONE;
            end else begin
                i <= i + 1'b1;
                for (int tt = 0; tt < D; tt++)
                    q_r[tt] <= q_flat[((32'(i) + 32'd1)*D + tt)*8 +: 8];
                j <= '0; t <= '0;
                state <= S_SCORE;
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
