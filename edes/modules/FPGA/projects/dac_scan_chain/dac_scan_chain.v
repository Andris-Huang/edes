//------------------------------------------------------------------------
// dac_scan_chain.v  -  XEM7001 driver for the 8 ch x 16 b (128 b) cryo-DAC
//                      scan chain. Successor of test_registers.v: same host
//                      protocol, but all 128 bits are shifted and a real
//                      scan_clk is generated alongside the data.
//
// Endpoints:
//   WireIn  0x03 : bit 0     = write strobe (toggle -> latch byte)
//                  bits 8:1  = data byte; byte n fills in[8n+7:8n]
//                  bit 9     = read strobe (toggle -> next captured byte)
//                  bit 10    = reset (hold high, then low)
//   WireIn  0x04 : scan_clk half period in ti_clk cycles (48 MHz);
//                  values < 4 use the default of 24 (= 1 MHz scan_clk)
//   WireIn  0x05 : bit 15    = static mode: drive the pins from bits 2:0
//                  bits 2:0  = {scan_en, scan_clk, scan_in} levels
//                  bits 5:4  = scan_en mode when not static:
//                              0 = high for the duration of each shift
//                              1 = always high
//                              2 = follows scan_clk (low while idle)
//   WireOut 0x21 : bits 9:2  = captured byte (recv[8n+7:8n], n = read count)
//                  bit 14    = busy (shifting)
//                  bit 15    = done (128 bits shifted, capture valid)
//   WireOut 0x22 : bits 2:0  = live {en_ret, clk_ret, scan_out} input levels
//                  bit 4     = en_ret was high at every bit of the last shift
//   WireOut 0x23 : clk_ret rising edges counted during the last shift (128)
//
// Scan timing, per bit k = 0..127 (in[0] first):
//   scan_clk low  : scan_in <= in[k]; scan_out sampled at the end -> recv[k]
//   scan_clk high : chain latches scan_in on the rising edge
//   scan_en is high from half a period before the first bit until the
//   falling scan_clk edge after the last. With a direct scan_in -> scan_out wire recv == in;
//   with the DAC chain in place recv holds the chain's previous contents.
//
// clk_ret / en_ret are scan_clk / scan_en looped back (through the level
// shifter) for testing; leave them unconnected once the DAC is in place.
//
// Pins (FPGA outputs on the odd row of JP2):
//   digi[0]  T5 JP2-39 = scan_in     clk_out R5 JP2-37 = scan_clk
//   digi[1]  P5 JP2-35 = scan_en     digi_in M4 JP2-17 = scan_out
//   clk_ret  M2 JP2-15 = scan_clk back   en_ret L3 JP2-13 = scan_en back
//   digi[2]  R7 JP2-44 = 1           digi[3] F2 JP1-7  = 0
//------------------------------------------------------------------------
`default_nettype none

module dac_scan_chain (
	input  wire [7:0]  hi_in,
	output wire [1:0]  hi_out,
	inout  wire [15:0] hi_inout,
	inout  wire        hi_aa,
	output wire        hi_muxsel,

	output wire [3:0]  digi,
	input  wire        digi_in,
	input  wire        clk_ret,
	input  wire        en_ret,
	output wire        clk_out
	);

assign hi_muxsel = 1'b0;

// FrontPanel host interface
wire        ti_clk;
wire [30:0] ok1;
wire [16:0] ok2;
wire [17*3-1:0] ok2x;

wire [15:0] ep03wire;
wire [15:0] ep04wire;
wire [15:0] ep05wire;
reg  [15:0] ep21data = 16'd0;
reg  [2:0]  sync0     = 3'b000;   // returned {en, clk, scan_out}, stage 1
reg  [2:0]  in_sync   = 3'b000;   // stage 2
reg  [15:0] clk_edges = 16'd0;    // returned scan_clk rising edges this shift
reg         clk_last  = 1'b0;
reg         en_ok     = 1'b0;     // returned scan_en high at every bit

okHost   okHI(.hi_in(hi_in), .hi_out(hi_out), .hi_inout(hi_inout), .hi_aa(hi_aa),
              .ti_clk(ti_clk), .ok1(ok1), .ok2(ok2));

okWireOR #(.N(3)) wireOR (ok2, ok2x);

okWireIn  wi03(.ok1(ok1),                          .ep_addr(8'h03), .ep_dataout(ep03wire));
okWireIn  wi04(.ok1(ok1),                          .ep_addr(8'h04), .ep_dataout(ep04wire));
okWireIn  wi05(.ok1(ok1),                          .ep_addr(8'h05), .ep_dataout(ep05wire));
okWireOut wo21(.ok1(ok1), .ok2(ok2x[0*17 +: 17]), .ep_addr(8'h21), .ep_datain(ep21data));
okWireOut wo22(.ok1(ok1), .ok2(ok2x[1*17 +: 17]), .ep_addr(8'h22), .ep_datain({11'd0, en_ok, 1'b0, in_sync}));
okWireOut wo23(.ok1(ok1), .ok2(ok2x[2*17 +: 17]), .ep_addr(8'h23), .ep_datain(clk_edges));

// Scan chain pins
reg scan_in  = 1'b0;
reg scan_en  = 1'b0;
reg scan_clk = 1'b0;
wire static_mode = ep05wire[15];
wire [1:0] en_mode = ep05wire[5:4];
wire en_pin = (en_mode == 2'd1) ? 1'b1 : (en_mode == 2'd2) ? scan_clk : scan_en;
assign digi[0] = static_mode ? ep05wire[0] : scan_in;
assign digi[1] = static_mode ? ep05wire[2] : en_pin;
assign digi[2] = 1'b1;
assign digi[3] = 1'b0;
assign clk_out = static_mode ? ep05wire[1] : scan_clk;

// Returned signals are asynchronous to ti_clk: two-flop synchronizers
always @(posedge ti_clk) begin
	sync0   <= {en_ret, clk_ret, digi_in};
	in_sync <= sync0;
end
wire scan_out = in_sync[0];

wire [15:0] half_period = (ep03wire[10] || ep04wire < 16'd4) ? 16'd24 : ep04wire;

localparam S_LOAD = 2'd0, S_LEAD = 2'd1, S_LOW = 2'd2, S_HIGH = 2'd3;

reg [127:0] in   = 128'd0;
reg [127:0] recv = {128{1'b1}};
reg [4:0]   count      = 5'd0;    // bytes written
reg [3:0]   count_read = 4'd0;    // bytes read back
reg [6:0]   bit_idx    = 7'd0;
reg [15:0]  timer      = 16'd0;
reg [1:0]   state      = S_LOAD;
reg         done       = 1'b0;
reg         last_wr    = 1'b0;
reg         last_rd    = 1'b0;
integer i;

always @(posedge ti_clk) begin
	last_wr  <= ep03wire[0];
	last_rd  <= ep03wire[9];
	clk_last <= in_sync[1];
	if (in_sync[1] && !clk_last) clk_edges <= clk_edges + 1;

	if (ep03wire[10]) begin
		in         <= 128'd0;
		recv       <= {128{1'b1}};
		count      <= 5'd0;
		count_read <= 4'd0;
		bit_idx    <= 7'd0;
		timer      <= 16'd0;
		state      <= S_LOAD;
		done       <= 1'b0;
		scan_in    <= 1'b0;
		scan_en    <= 1'b0;
		scan_clk   <= 1'b0;
		ep21data   <= 16'd0;
	end else begin
		// Host writes one byte per toggle of bit 0
		if (state == S_LOAD && ep03wire[0] != last_wr) begin
			for (i = 0; i < 8; i = i + 1)
				in[count*8 + i] <= ep03wire[i+1];
			count <= count + 1;
			done  <= 1'b0;
		end

		// Host reads one captured byte per toggle of bit 9
		if (ep03wire[9] != last_rd) begin
			for (i = 0; i < 8; i = i + 1)
				ep21data[i+2] <= recv[count_read*8 + i];
			count_read <= count_read + 1;
		end
		ep21data[14] <= (state != S_LOAD);
		ep21data[15] <= done;

		// Shift engine
		case (state)
		S_LOAD: if (count == 5'd16) begin
			scan_en    <= 1'b1;
			timer      <= 16'd0;
			bit_idx    <= 7'd0;
			count_read <= 4'd0;
			clk_edges  <= 16'd0;
			en_ok      <= 1'b1;
			state      <= S_LEAD;
		end
		S_LEAD: if (timer == half_period - 1) begin
			timer   <= 16'd0;
			scan_in <= in[0];
			state   <= S_LOW;
		end else timer <= timer + 1;
		S_LOW: if (timer == half_period - 1) begin
			timer         <= 16'd0;
			recv[bit_idx] <= scan_out;
			en_ok         <= en_ok & in_sync[2];
			scan_clk      <= 1'b1;
			state         <= S_HIGH;
		end else timer <= timer + 1;
		S_HIGH: if (timer == half_period - 1) begin
			timer    <= 16'd0;
			scan_clk <= 1'b0;
			if (bit_idx == 7'd127) begin
				scan_en <= 1'b0;
				scan_in <= 1'b0;
				count   <= 5'd0;
				done    <= 1'b1;
				state   <= S_LOAD;
			end else begin
				bit_idx <= bit_idx + 1;
				scan_in <= in[bit_idx + 1];
				state   <= S_LOW;
			end
		end else timer <= timer + 1;
		endcase
	end
end

endmodule
`default_nettype wire
