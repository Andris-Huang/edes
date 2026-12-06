`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 06/26/2026 04:52:16 PM
// Design Name: 
// Module Name: testHartmut
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module test_registers(
     input wire [7:0] hi_in,
     output wire [1:0] hi_out,
     inout wire [15:0] hi_inout,
     inout wire hi_aa,
     output wire hi_muxsel,
     output reg [7:0] led,
     input wire clk1,
     input wire [3:0] button,
     output wire [3:0] digi,
     input wire digi_in,
     output wire clk_out
     );
 
     wire ti_clk;
     wire [15:0] dataA;
     wire [31:0] counter;
     wire [15:0] count_by;
     wire [16:0] ok2;
     wire [30:0] ok1;
     
     assign hi_muxsel = 1'b0;
     
     extraStuff(.pin(clk_out),.clk(clk1));
     
     okHost okHI( 
          .hi_in(hi_in),
          .hi_out(hi_out),
          .hi_inout(hi_inout),
          .hi_aa(hi_aa),
          .ti_clk(ti_clk), // This is your master interface clock!
          .ok1(ok1),
          .ok2(ok2)
     );

     wire [15:0] ep03data;
     okWireIn wire03 (
          .ok1(ok1),
          .ep_addr(8'h03),
          .ep_dataout(ep03data)
     );
     
     reg [15:0] ep21data;
     okWireOut wire21 (
          .ok1(ok1),
          .ok2(ok2),
          .ep_addr(8'h21),
          .ep_datain(ep21data)
     );
    
    reg out;
    reg enable;
    reg read;
    assign digi[0] = out;
    assign digi[1] = enable;
    assign digi[2] = 1'b1;
    assign digi[3] = ep03data[3];
   
    reg [127:0] in;
    reg [127:0] recieved;
    reg [15:0] count;
    reg [15:0] count_read;
    integer i;
    reg needed = 1'b1;
    reg needed_read = 1'b1;
    reg [10:0] pointer;
    reg [10:0] cycle_track;
    reg read_flag = 1'b0;
    reg now_read = 1'b0;
    reg readable = 1'b0;
    // To safely detect when a wire *changes* state (software toggle)
    reg last_ep03_0;
    reg last_ep03_9;
    
    
    // Use the Opal Kelly Host clock for sequential logic
    always @(posedge ti_clk) begin
        // 1. Keep track of the previous states to detect transitions
        last_ep03_0 <= ep03data[0];
        last_ep03_9 <= ep03data[9];
        
        if (ep03data[10] == 1'b1) begin
            // RESET STATE (Now works cleanly as a one-time reset)
            in          <= 128'd0;
            recieved    <= {128{1'b1}};
            count       <= 16'd0;
            count_read  <= 16'd0;
            needed      <= 1'b1;
            needed_read <= 1'b1;
            ep21data    <= 16'd0;
            pointer <= 128'b0;
            readable <= 1'b0;
        end else begin
            
            // 2. Data Writing Logic (Triggers only when ep03data[0] toggles)
            if (ep03data[0] != last_ep03_0) begin
                for (i = 1; i < 9; i = i + 1) begin
                    in[(count * 8) + i - 1] <= ep03data[i];
                end
                count <= count + 1;
            end
            
            // 3. Data Reading Logic (Triggers only when ep03data[9] toggles)
            if (ep03data[9] != last_ep03_9) begin
                ep21data[1] <= 1'b1;
                for (i = 2; i < 10; i = i + 1) begin
                    ep21data[i] <= recieved[(i - 2) + (count_read * 8)];
                end
                count_read <= count_read + 1;
            end else begin
                ep21data[1] <= 1'b0; // Pull read flag low when not actively changing
            end
            
            
            if (count == 15'd16) begin
              now_read <= 1'b1;
              enable <= 1'b1;
              out <= in[pointer];
              pointer <= pointer + 1;
              if (pointer == 10'd126) begin
                count <= 1'b0;
                in <= 128'b0;
                enable <= 1'b0;
                //read_flag <= 1'b1;
                
              end
            end
            
//            if (read_flag) begin
                
//                cycle_track <= cycle_track + 1;
//                if (cycle_track == 10'd126) begin
//                    now_read = 1'b1;
//                    read_flag = 1'b0;
//                    cycle_track <= 10'd0;
//                end else begin
//                    now_read = 1'b0;
//                end
//            end
                
                
            if (now_read) begin
                recieved[cycle_track] <= digi_in;
                cycle_track <= cycle_track + 1;
                if (cycle_track == 10'd127) begin
                    now_read <= 1'b0;
                    cycle_track <= 10'd0;
                    readable <= 1'b1;
                    end
               end
        end
    end
endmodule

module extraStuff(output wire pin, input wire clk, output reg recieved, output reg in);
    reg help;
    assign pin = help;
    always @(clk) begin
        if (clk) begin
            help = 1'b1;
        end else begin
            help = 1'b0;
        end end
endmodule