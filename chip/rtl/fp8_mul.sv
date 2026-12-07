`default_nettype none
// ---------------------------------------------------------------------------
// fp8_mul — E4M3 (1-4-3) multiply, round-to-nearest-even, saturating.
//
//   layout : s eeee mmm, exponent bias 7
//   range  : +-448 (0x7E), subnormals down to 2^-9 (0x01)
//   special: 0x7F / 0xFF are NaN and propagate as 0x7F
//
// Method: decode both operands to (sign, 4-bit significand in [8,15],
// signed exponent), multiply the significands (max 225), normalise once,
// then round the 3 discarded bits with a guard/sticky pair.  Results below
// 2^-6 are rounded in units of 2^-9 (the subnormal grid); results above 448
// saturate.  One rounding, at the output — no double-rounding.
//
// The Python reference is ../bittrue/fp8.py::mul_bits, and the testbench
// replays that reference for all 65,536 input pairs.
// ---------------------------------------------------------------------------
module fp8_mul (
  input  logic [7:0] a,
  input  logic [7:0] b,
  output logic [7:0] y
);

  // value = sig * 2**(ex - 3), sig in [8,15]; sig = 0 means zero.
  function automatic void decode(input  logic [6:0] v,
                                 output logic [3:0] sig,
                                 output logic signed [5:0] ex);
    logic [3:0] e;
    logic [2:0] m;
    e = v[6:3];
    m = v[2:0];
    if (e != 0) begin
      sig = 4'(8 + m);
      ex  = $signed({2'b00, e}) - 6'sd7;
    end else begin
      // subnormal: value = m * 2^-9, renormalised so sig is in [8,15]
      case (m)
        3'd0:    begin sig = 4'd0;  ex = -6'sd15; end
        3'd1:    begin sig = 4'd8;  ex = -6'sd9;  end
        3'd2:    begin sig = 4'd8;  ex = -6'sd8;  end
        3'd3:    begin sig = 4'd12; ex = -6'sd8;  end
        3'd4:    begin sig = 4'd8;  ex = -6'sd7;  end
        3'd5:    begin sig = 4'd10; ex = -6'sd7;  end
        3'd6:    begin sig = 4'd12; ex = -6'sd7;  end
        default: begin sig = 4'd14; ex = -6'sd7;  end
      endcase
    end
  endfunction

  localparam logic [6:0] MAG_MAX = 7'h7E;   // 448
  localparam logic [6:0] MAG_NAN = 7'h7F;   // 0x7F/0xFF

  always_comb begin
    automatic logic [3:0]        sa, sb;
    automatic logic signed [5:0] xa, xb, xp, ef, ef2;
    automatic logic [7:0]        pr, p, q, mq, mk;
    automatic logic [4:0]        rg;
    automatic logic [3:0]        sh;
    automatic logic              lost, gd, st;
    automatic logic [6:0]        mag;

    decode(a[6:0], sa, xa);
    decode(b[6:0], sb, xb);

    pr = sa * sb;          // 0 .. 225 (fits 8 bits)
    xp = xa + xb;

    // normalise: p in [64,127], value = (p + lost/2) * 2**(xp - 6).
    // The bit shifted out is sticky, not discarded: it decides ties.
    if (pr[7]) begin
      lost = pr[0];
      p    = pr >> 1;
      xp   = xp + 6'sd1;
    end else begin
      lost = 1'b0;
      p    = pr;
    end

    ef = xp + 6'sd7;       // E4M3 exponent field of the result

    if (ef >= 6'sd1) begin
      // ---- normal range: round p[2:0] with guard/sticky, ties to even ----
      rg = p[7:3] + {4'b0, p[2] & (((|p[1:0]) | lost) | p[3])};
      if (ef > 6'sd15) begin
        mag = MAG_MAX;                              // exponent overflow
      end else if (ef == 6'sd15 && rg >= 5'd15) begin
        mag = MAG_MAX;                              // 480/512 -> 448; 0x7F is NaN
      end else if (rg == 5'd16) begin
        ef2 = ef + 6'sd1;                           // significand carry
        mag = (ef2 > 6'sd15) ? MAG_MAX : {ef2[3:0], 3'b000};
      end else begin
        mag = {ef[3:0], rg[2:0]};
      end
    end else begin
      // ---- subnormal / underflow: round p / 2**sh in units of 2**-9 ----
      sh  = 4'(-xp - 6'sd3);                        // sh in [4,15] here
      q   = p >> sh;
      mk  = (8'd1 << (sh - 4'd1)) - 8'd1;           // low (sh-1) bits
      gd  = ((p >> (sh - 4'd1)) & 8'h01) != 8'h00;
      st  = (|(p & mk)) | q[0] | lost;
      mq  = q + {7'b0, (gd & st)};
      if (mq == 8'd0) begin
        mag = 7'b0;                                 // underflow to signed zero
      end else if (mq >= 8'd8) begin
        mag = {4'd1, 3'b000};                       // rounds up to 2^-6
      end else begin
        mag = {4'd0, mq[2:0]};
      end
    end

    y = ((a[6:0] == 7'h7F) || (b[6:0] == 7'h7F))
        ? {1'b0, MAG_NAN}
        : {(a[7] ^ b[7]), mag};
  end

endmodule

`default_nettype wire
