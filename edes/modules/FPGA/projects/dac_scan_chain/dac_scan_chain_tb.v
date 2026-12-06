// Testbench for dac_scan_chain: scan_in is wired straight back to scan_out
// (the FPGA-only loopback), 128 random bits are written through WireIn 0x03
// exactly as FPGA.py does, and the capture is read back through WireOut 0x21.
`timescale 1ns/1ps
`default_nettype none

module dac_scan_chain_tb;

	reg  [7:0]  hi_in;
	wire [1:0]  hi_out;
	wire [15:0] hi_inout;
	wire        hi_aa;
	wire        hi_muxsel;
	wire [3:0]  digi;
	wire        clk_out;

	dac_scan_chain dut (
		.hi_in(hi_in), .hi_out(hi_out), .hi_inout(hi_inout), .hi_aa(hi_aa),
		.hi_muxsel(hi_muxsel), .digi(digi), .digi_in(digi[0]),
		.clk_ret(clk_out), .en_ret(digi[1]), .clk_out(clk_out));

	// Required by okHostCalls.v
	parameter BlockDelayStates = 5;
	parameter ReadyCheckDelay  = 5;
	parameter PostReadyDelay   = 5;
	parameter pipeInSize       = 16;
	parameter pipeOutSize      = 16;
	reg [7:0] pipeIn  [0:(pipeInSize-1)];
	reg [7:0] pipeOut [0:(pipeOutSize-1)];

	integer errors = 0;
	integer n, k, rises;
	reg [127:0] data, back;
	reg [15:0]  wire03;
	reg [15:0]  status;
	reg         static_test = 1'b0;
	reg  [1:0]  en_mode = 2'd0;

	// Count scan_clk rising edges and check scan_in only changes while low
	always @(posedge clk_out) rises = rises + 1;
	always @(digi[0]) if (clk_out === 1'b1 && !static_test) begin
		$display("FAIL: scan_in changed while scan_clk high at %t", $time);
		errors = errors + 1;
	end

	// en_mode 2: scan_en must track scan_clk
	always @(digi[1] or clk_out) #1 if (en_mode == 2'd2 && !static_test && digi[1] !== clk_out) begin
		$display("FAIL: scan_en %b != scan_clk %b in follow mode at %t", digi[1], clk_out, $time);
		errors = errors + 1;
	end

	task run_pattern(input [127:0] pat, input [15:0] half);
	begin
		rises = 0;
		SetWireInValue(8'h04, half, 16'hffff);
		SetWireInValue(8'h05, {10'd0, en_mode, 4'd0}, 16'hffff);
		SetWireInValue(8'h03, 16'h0400, 16'hffff);   // reset
		UpdateWireIns;
		SetWireInValue(8'h03, 16'h0000, 16'hffff);
		UpdateWireIns;
		wire03 = 16'h0000;
		for (n = 0; n < 16; n = n + 1) begin
			wire03[8:1] = pat[n*8 +: 8];
			SetWireInValue(8'h03, wire03, 16'hffff); UpdateWireIns;
			wire03[0] = ~wire03[0];
			SetWireInValue(8'h03, wire03, 16'hffff); UpdateWireIns;
		end
		status = 16'h0000;
		while (!status[15]) begin
			UpdateWireOuts;
			status = GetWireOutValue(8'h21);
		end
		for (n = 0; n < 16; n = n + 1) begin
			wire03[9] = ~wire03[9];
			SetWireInValue(8'h03, wire03, 16'hffff); UpdateWireIns;
			UpdateWireOuts;
			back[n*8 +: 8] = GetWireOutValue(8'h21) >> 2;
		end
		if (back !== pat) begin
			$display("FAIL: half=%0d sent %h got %h", half, pat, back);
			errors = errors + 1;
		end else
			$display("ok:   half=%0d loopback %h", half, back);
		if (rises != 128) begin
			$display("FAIL: %0d scan_clk rising edges, expected 128", rises);
			errors = errors + 1;
		end
		UpdateWireOuts;
		if (GetWireOutValue(8'h23) !== 16'd128 || (en_mode != 2'd2 && ((GetWireOutValue(8'h22) >> 4) & 1) !== 1)) begin
			$display("FAIL: clk_ret edges %0d, en_ok %0d", GetWireOutValue(8'h23), GetWireOutValue(8'h22) >> 4 & 1);
			errors = errors + 1;
		end
		if (digi[1] !== (en_mode == 2'd1)) begin
			$display("FAIL: scan_en %b after shift in mode %0d", digi[1], en_mode);
			errors = errors + 1;
		end
	end
	endtask

	initial begin
		FrontPanelReset;
		run_pattern({64{2'b01}}, 16'd0);
		run_pattern({1'b1, 126'd0, 1'b1}, 16'd4);
		for (k = 0; k < 3; k = k + 1) begin
			data = {$random, $random, $random, $random};
			run_pattern(data, 16'd5 + k);
		end
		en_mode = 2'd1; run_pattern(data, 16'd6);
		en_mode = 2'd2; run_pattern(data, 16'd6);
		en_mode = 2'd0;
		// Static mode: every pin combination comes back on the inputs
		static_test = 1'b1;
		for (k = 0; k < 8; k = k + 1) begin
			SetWireInValue(8'h05, 16'h8000 | k, 16'hffff); UpdateWireIns;
			#200;
			UpdateWireOuts;
			if ((GetWireOutValue(8'h22) & 16'h7) !== k) begin
				$display("FAIL: static %b read back %b", k[2:0], GetWireOutValue(8'h22) & 16'h7);
				errors = errors + 1;
			end
		end
		$display("ok:   static levels");
		if (errors == 0) $display("PASS");
		else             $display("FAILED with %0d error(s)", errors);
		$finish;
	end

	`include "okHostCalls.v"
endmodule
`default_nettype wire
