// -----------------------------------------------------------------------------
// requant.sv — INT32 accumulator -> INT8 with arithmetic right shift,
// round-half-up and symmetric saturation.
//
// The rounding constant is added in IW+1 bits. This is not cosmetic: adding it
// in IW bits wraps values just above the positive maximum to a large negative
// number, which then saturates to -128 instead of +127. The extra bit is the
// difference between a correct and a wrong datapath (found by tb_requant).
//
//   shift == 0 : y = x[7:0] (truncate, sat stays 0)
//   shift >  0 : y = sat8( (x + (1 << (shift-1))) >>> shift )
// -----------------------------------------------------------------------------
`timescale 1ns/1ps
module requant #(
  parameter int IW = 32,
  parameter int OW = 8
) (
  input  logic [IW-1:0]   x,
  input  logic [4:0]      shift,
  output logic [OW-1:0]   y,
  output logic            sat
);

  localparam int WW = IW + 1;          // one bit of headroom for the rounding add

  logic signed [IW-1:0] xs;
  logic signed [WW-1:0] xw;
  logic signed [WW-1:0] rw;
  logic signed [WW-1:0] sw;
  logic signed [WW-1:0] shifted;

  localparam logic signed [WW-1:0] HI = (WW'(1) <<< (OW-1)) - 1;   //  127
  localparam logic signed [WW-1:0] LO = -(WW'(1) <<< (OW-1));      // -128

  assign xs = $signed(x);
  assign xw = {{(WW-IW){xs[IW-1]}}, xs};

  // round-half-up: add 2^(shift-1) before the arithmetic shift
  assign rw = (shift == 0) ? '0 : ({{(WW-1){1'b0}}, 1'b1} <<< (shift - 1));
  assign sw = xw + rw;
  assign shifted = (shift == 0) ? xw : (sw >>> shift);

  always_comb begin
    sat = 1'b0;
    if (shift == 0) begin
      y = shifted[OW-1:0];                 // truncate, no saturation
    end else if (shifted > HI) begin
      y = HI[OW-1:0]; sat = 1'b1;
    end else if (shifted < LO) begin
      y = LO[OW-1:0]; sat = 1'b1;
    end else begin
      y = shifted[OW-1:0];
    end
  end

endmodule
