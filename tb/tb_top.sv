// -----------------------------------------------------------------------
// tb_top.sv - UVM top for micro_cnn (Verilator port)
// Run simulations from the project root so MEM_DIR="mem/" resolves.
// -----------------------------------------------------------------------
`timescale 1ns/1ps
`include "mc_defines.svh"

module tb_top;

    import uvm_pkg::*;
    import mc_pkg::*;
    `include "uvm_macros.svh"

    localparam CLK_PERIOD = 10;

    logic clk = 1'b0;
    always #(CLK_PERIOD/2) clk = ~clk;

    mc_if vif (clk);

    initial vif.reset = 1'b1;

    micro_cnn #(
        .CONV1_W_FILE ({`MEM_DIR, "conv1_w.mem"}),
        .CONV1_B_FILE ({`MEM_DIR, "conv1_b.mem"}),
        .CONV2_W_FILE ({`MEM_DIR, "conv2_w.mem"}),
        .CONV2_B_FILE ({`MEM_DIR, "conv2_b.mem"}),
        .FC_W_FILE    ({`MEM_DIR, "fc_w.mem"}),
        .FC_B_FILE    ({`MEM_DIR, "fc_b.mem"})
    ) dut (
        .clk         (clk),
        .reset       (vif.reset),
        .img_we      (vif.img_we),
        .img_addr    (vif.img_addr),
        .img_data    (vif.img_data),
        .start       (vif.start),
        .busy        (vif.busy),
        .done        (vif.done),
        .logits_flat (vif.logits_flat),
        .pred        (vif.pred)
    );

    // White-box probes used only by mc_reset_test.
    // The testbench accesses these internal signals hierarchically.
    assign vif.dbg_state = dut.state;
    assign vif.dbg_layer = dut.layer;

    initial begin
        uvm_config_db #(mc_vif_t)::set(null, "uvm_test_top.*", "vif", vif);
        run_test("mc_mnist_test");
    end

    // Compile with --trace-fst. Enable dumping at runtime with +WAVES.
    initial begin
        if ($test$plusargs("WAVES")) begin
            $dumpfile("micro_cnn.fst");
            $dumpvars(0, tb_top);
        end
    end

endmodule
