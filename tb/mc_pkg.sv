// -----------------------------------------------------------------------
// mc_pkg.sv - UVM package for the micro_cnn testbench
// -----------------------------------------------------------------------
`include "mc_defines.svh"

package mc_pkg;

    import uvm_pkg::*;
    `include "uvm_macros.svh"

    localparam int IMG_W     = 28;
    localparam int IMG_PIX   = IMG_W * IMG_W;   // 784
    localparam int N_CLASSES = 10;

    // per-image timeout; one inference takes ~137k cycles
    localparam int IMAGE_TIMEOUT_CYCLES = 400_000;

    // quantisation constants - exact values from model_data.h
    localparam int CONV1_M0 = 2023435029, CONV1_SHIFT = -9,  CONV1_IN_ZP = -128, CONV1_OUT_ZP = -128;
    localparam int CONV2_M0 = 1672637759, CONV2_SHIFT = -8,  CONV2_IN_ZP = -128, CONV2_OUT_ZP = -128;
    localparam int FC_M0    = 1586550534, FC_SHIFT    = -10, FC_IN_ZP    = -128, FC_OUT_ZP    = -8;

    typedef byte signed pix_t;              // int8 pixel
    typedef pix_t       image_t[IMG_PIX];   // row-major y*28+x

    typedef virtual mc_if mc_vif_t;

    // micro_cnn FSM encodings - must match the S_* localparams in micro_cnn.v.
    // Only used by mc_reset_test (via the vif.dbg_state probe).
    typedef enum logic [3:0] {
        ST_IDLE = 4'd0, ST_GA   = 4'd1, ST_GB   = 4'd2, ST_CLR    = 4'd3, ST_STREAM = 4'd4,
        ST_POST = 4'd5, ST_POOL = 4'd6, ST_ARGMAX = 4'd7, ST_DONE = 4'd8
    } dut_state_e;

    `include "mc_ref_model.sv"
    `include "mc_dataset.sv"
    `include "mc_items.sv"
    `include "mc_sequences.sv"
    `include "mc_driver.sv"
    `include "mc_monitor.sv"
    `include "mc_agent.sv"
    `include "mc_scoreboard.sv"
    `include "mc_coverage.sv"
    `include "mc_env.sv"
    `include "mc_tests.sv"

endpackage
