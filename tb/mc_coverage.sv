// -----------------------------------------------------------------------
// mc_coverage.sv - functional coverage on scoreboard verdicts
//
//   cg       (completed inferences)
//     cp_pred : every class 0-9 was predicted at least once
//     cp_src  : both MNIST images and synthetic images were run
//     cp_sat  : output requantisation clamped at -128 and at 127
//               (mc_sat_test)
//   cg_reset (inferences aborted by reset - mc_reset_test)
//     cp_state: reset arrived in every busy FSM state
//     cp_layer: ... and in every layer
// -----------------------------------------------------------------------
class mc_coverage extends uvm_subscriber #(mc_check);
    `uvm_component_utils(mc_coverage)

    mc_check c;

    covergroup cg;
        cp_pred : coverpoint c.pred { bins cls[] = {[0:9]}; }
        cp_src  : coverpoint c.src;
        cp_sat_lo : coverpoint c.sat_lo { bins hit = {1}; }
        cp_sat_hi : coverpoint c.sat_hi { bins hit = {1}; }
    endgroup

    covergroup cg_reset;
        cp_state : coverpoint c.abort_state {
            bins ga     = {ST_GA};
            bins gb     = {ST_GB};
            bins clr    = {ST_CLR};
            bins stream = {ST_STREAM};
            bins post   = {ST_POST};
            bins pool   = {ST_POOL};
            bins argmax = {ST_ARGMAX};
        }
        cp_layer : coverpoint c.abort_layer {
            bins conv1 = {0};
            bins conv2 = {1};
            bins fc    = {2};
        }
    endgroup

    function new(string name, uvm_component parent);
        super.new(name, parent);
        cg       = new();
        cg_reset = new();
    endfunction

    function void write(mc_check t);
        c = t;
        if (t.aborted) cg_reset.sample();
        else           cg.sample();
    endfunction

    function void report_phase(uvm_phase phase);
        `uvm_info("COV",
                  $sformatf("Overall functional coverage = %0.1f%%",
                            cg.get_coverage()),
                  UVM_NONE)

        `uvm_info("COV",
                  $sformatf("Reset functional coverage = %0.1f%%",
                            cg_reset.get_coverage()),
                  UVM_NONE)
    endfunction

endclass
