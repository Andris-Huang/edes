// Testbench for Examples/Counters/XEM7001-Verilog/Counters.v
// Drives the design through the FrontPanel host simulation model
// (okHostCalls.v), the same endpoints the PC software would use.
`timescale 1ns/1ps
`default_nettype none

module Counters_tb;

	reg  [7:0]  hi_in;
	wire [1:0]  hi_out;
	wire [15:0] hi_inout;
	wire        hi_aa;
	wire        hi_muxsel;
	wire [7:0]  led;
	reg  [3:0]  button = 4'b1111;   // active low, none pressed
	reg         clk1 = 1'b0;
	reg         clk2 = 1'b0;

	always #5  clk1 = ~clk1;
	always #10 clk2 = ~clk2;

	Counters dut (
		.hi_in(hi_in), .hi_out(hi_out), .hi_inout(hi_inout), .hi_aa(hi_aa),
		.hi_muxsel(hi_muxsel), .clk1(clk1), .clk2(clk2), .led(led), .button(button));

	// Required by okHostCalls.v
	parameter BlockDelayStates = 5;
	parameter ReadyCheckDelay  = 5;
	parameter PostReadyDelay   = 5;
	parameter pipeInSize       = 16;
	parameter pipeOutSize      = 16;
	reg [7:0] pipeIn  [0:(pipeInSize-1)];
	reg [7:0] pipeOut [0:(pipeOutSize-1)];

	integer    errors = 0;
	integer    i;
	reg [15:0] val;

	task check(input [15:0] got, input [15:0] exp, input [8*24-1:0] what);
		if (got !== exp) begin
			$display("FAIL: %0s = 0x%04h, expected 0x%04h", what, got, exp);
			errors = errors + 1;
		end else
			$display("ok:   %0s = 0x%04h", what, got);
	endtask

	initial begin
		FrontPanelReset;

		// autocount off
		SetWireInValue(8'h00, 16'h0000, 16'hffff);
		UpdateWireIns;

		// Counter 1: tick every clk1 cycle (bypass the /4M divider)
		force dut.clk1div = 1'b1;

		// Count 255 cycles (0x00 -> 0xFF, every led bit toggles), reset (all 4
		// buttons pressed) for 1 cycle, count 10 more
		for (i = 0; i < 266; i = i + 1) begin
			if      (i == 255) button = 4'b0000;
			else if (i == 256) button = 4'b1111;
			@(posedge clk1);
			#1 $display("cycle %3d: button = %b, count1 = 0x%02h",
			            i + 1, button, dut.count1);
			if (i == 254) check(dut.count1, 16'h00ff, "count1 before reset");
			if (i == 255) check(dut.count1, 16'h0000, "count1 after reset");
		end
		check(dut.count1, 16'h000a, "count1 after 10 more");

		if (errors == 0) $display("PASS");
		else             $display("FAILED with %0d error(s)", errors);
		$finish;
	end

	`include "okHostCalls.v"
endmodule
`default_nettype wire
