// -----------------------------------------------------------------------
// mc_if.sv - interface between the UVM testbench and micro_cnn
//
// Timing convention: driver drives on negedge clk, monitor samples on
// posedge clk.
// -----------------------------------------------------------------------
interface mc_if (input logic clk);

    logic               reset;
    logic               img_we;
    logic        [9:0]  img_addr;
    logic signed [7:0]  img_data;
    logic               start;
    logic               busy;
    logic               done;
    logic        [79:0] logits_flat;
    logic        [3:0]  pred;

    // white-box probes, driven from tb_top (not DUT ports): FSM state and
    // current layer. Only mc_reset_test uses them, to reset in a chosen state.
    logic        [3:0]  dbg_state;
    logic        [1:0]  dbg_layer;

    // done is a single-cycle pulse
    a_done_pulse: assert property (@(posedge clk) disable iff (reset)
        done |=> !done)
        else $error("done held high for more than one cycle");

    // busy drops together with done
    a_done_not_busy: assert property (@(posedge clk) disable iff (reset)
        done |-> !busy)
        else $error("busy still high while done");

    // results are fully known when done
    a_result_known: assert property (@(posedge clk) disable iff (reset)
        done |-> !$isunknown({logits_flat, pred}))
        else $error("logits/pred contain X/Z at done");

    a_pred_range: assert property (@(posedge clk) disable iff (reset)
        done |-> pred < 4'd10)
        else $error("pred = %0d is not a valid class", pred);

    // TB-side protocol rules (catch driver bugs)
    a_no_write_busy: assert property (@(posedge clk) disable iff (reset)
        img_we |-> !busy)
        else $error("image written while DUT is busy");

    a_no_start_busy: assert property (@(posedge clk) disable iff (reset)
        start |-> !busy)
        else $error("start pulsed while DUT is busy (would be ignored)");

endinterface
