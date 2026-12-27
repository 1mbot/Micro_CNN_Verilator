// -----------------------------------------------------------------------
// mc_tests.sv - tests (select with +UVM_TESTNAME=<name>)
//
//   mc_mnist_test   : all MNIST images from image.mem (default) - same
//                     stimulus as tb_microcnn.v
//   mc_single_test  : one MNIST image, +IMG_IDX=<n> (default 0)
//   mc_random_test  : +NUM_ITEMS random-noise images
//   mc_sparse_test  : +NUM_ITEMS MNIST-like sparse random images
//   mc_corner_test  : directed images (black, white, stripes, border, ...)
//   mc_sat_test     : images that clamp an output logit at 127 / -128
//                     (sat_images.mem, from tools/gen_sat_images.py)
//   mc_reset_test   : reset mid-inference in every FSM state and layer,
//                     each followed by a full inference that must pass
//   mc_regress_test : all of the above
//
// Each image takes ~137k cycles, so keep NUM_ITEMS small (default 5).
// -----------------------------------------------------------------------
class mc_base_test extends uvm_test;
    `uvm_component_utils(mc_base_test)

    mc_env       env;
    int unsigned num_items = 5;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        env = mc_env::type_id::create("env", this);
        void'($value$plusargs("NUM_ITEMS=%d", num_items));
    endfunction

    function void end_of_elaboration_phase(uvm_phase phase);
        if (uvm_report_enabled(UVM_HIGH, UVM_INFO, "TOPO"))
            uvm_top.print_topology();
    endfunction

    virtual function mc_base_seq make_seq();
        return null;
    endfunction

    task run_phase(uvm_phase phase);
        mc_base_seq seq = make_seq();
        if (seq == null) return;
        phase.raise_objection(this);
        seq.num_items = num_items;
        seq.start(env.agt.sqr);
        #1us;
        phase.drop_objection(this);
    endtask

    function void report_phase(uvm_phase phase);
        uvm_report_server rs = uvm_report_server::get_server();
        if (rs.get_severity_count(UVM_ERROR) + rs.get_severity_count(UVM_FATAL) == 0)
            `uvm_info("TEST", "\n*** TEST PASSED ***", UVM_NONE)
        else
            `uvm_info("TEST", "\n*** TEST FAILED ***", UVM_NONE)
    endfunction
endclass


class mc_mnist_test extends mc_base_test;
    `uvm_component_utils(mc_mnist_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        return mc_mnist_seq::type_id::create("seq");
    endfunction
endclass


class mc_single_test extends mc_base_test;
    `uvm_component_utils(mc_single_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        mc_mnist_seq s = mc_mnist_seq::type_id::create("seq");
        int idx = 0;
        void'($value$plusargs("IMG_IDX=%d", idx));
        s.first = idx;
        s.count = 1;
        return s;
    endfunction
endclass


class mc_random_test extends mc_base_test;
    `uvm_component_utils(mc_random_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        return mc_random_seq::type_id::create("seq");
    endfunction
endclass


class mc_sparse_test extends mc_base_test;
    `uvm_component_utils(mc_sparse_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        return mc_sparse_seq::type_id::create("seq");
    endfunction
endclass


class mc_corner_test extends mc_base_test;
    `uvm_component_utils(mc_corner_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        return mc_corner_seq::type_id::create("seq");
    endfunction
endclass


class mc_sat_test extends mc_base_test;
    `uvm_component_utils(mc_sat_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        return mc_sat_seq::type_id::create("seq");
    endfunction
endclass


class mc_reset_test extends mc_base_test;
    `uvm_component_utils(mc_reset_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        return mc_reset_seq::type_id::create("seq");
    endfunction
endclass


class mc_regress_test extends mc_base_test;
    `uvm_component_utils(mc_regress_test)
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    virtual function mc_base_seq make_seq();
        return mc_regress_seq::type_id::create("seq");
    endfunction
endclass
