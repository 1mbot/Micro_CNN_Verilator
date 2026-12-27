// -----------------------------------------------------------------------
// mc_scoreboard.sv - checks every inference two ways
//
//   1. vs the SV reference model (bit-exact port of micro_cnn.c):
//      all 10 logits and pred must match - works for any image
//   2. if the image is one of the MNIST dataset images, also vs
//      ref_logits.mem (the C reference's own output), and the prediction
//      is scored against test_labels.mem for an accuracy figure
//
// An inference cut short by reset (mc_reset_test) is counted, not checked.
//
// At start-up it also runs the reference model over the whole dataset and
// compares with ref_logits.mem, so a broken model port is caught up front.
// -----------------------------------------------------------------------
`uvm_analysis_imp_decl(_img)
`uvm_analysis_imp_decl(_res)

class mc_scoreboard extends uvm_scoreboard;
    `uvm_component_utils(mc_scoreboard)

    uvm_analysis_imp_img #(mc_image_item, mc_scoreboard) img_imp;
    uvm_analysis_imp_res #(mc_result,     mc_scoreboard) res_imp;
    uvm_analysis_port    #(mc_check)                     check_ap;

    mc_dataset ds;

    typedef struct {
        image_t img;
        int     ds_idx;
        int     logits[N_CLASSES];
        int     pred;
    } exp_t;
    exp_t exp_q[$];

    int unsigned n_checked, n_fail, n_aborted;
    int unsigned n_ds, n_ds_correct, n_ds_ref_fail;
    int          lat_min = -1, lat_max;
    longint      lat_sum;

    function new(string name, uvm_component parent);
        super.new(name, parent);
        img_imp  = new("img_imp",  this);
        res_imp  = new("res_imp",  this);
        check_ap = new("check_ap", this);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        ds = mc_dataset::get();
    endfunction

    // reference model must reproduce ref_logits.mem exactly
    function void start_of_simulation_phase(uvm_phase phase);
        int bad = 0;
        for (int i = 0; i < ds.size(); i++) begin
            int lg[N_CLASSES];
            void'(ds.model.predict(ds.images[i], lg));
            foreach (lg[o])
                if (lg[o] != ds.ref_logit(i, o)) bad++;
        end
        if (bad)
            `uvm_error("MODEL", $sformatf("reference model disagrees with ref_logits.mem in %0d logits - model port is wrong", bad))
        else
            `uvm_info("MODEL", $sformatf("reference model reproduces ref_logits.mem for all %0d images", ds.size()), UVM_LOW)
    endfunction

    function void write_img(mc_image_item it);
        exp_t e;
        e.img    = it.get_image();
        e.ds_idx = ds.find(e.img);
        e.pred   = ds.model.predict(e.img, e.logits);
        exp_q.push_back(e);
    endfunction

    function void write_res(mc_result res);
        exp_t    e;
        mc_check chk;
        string   what, diffs = "";
        int      nbad = 0;

        if (exp_q.size() == 0) begin
            `uvm_error("SB", "DUT signalled done with no image started")
            return;
        end
        e    = exp_q.pop_front();
        what = (e.ds_idx >= 0) ? $sformatf("MNIST #%0d", e.ds_idx) : "synthetic image";

        // reset before done (mc_reset_test): nothing to compare - drop the
        // expectation and tell coverage which FSM state was interrupted
        if (res.aborted) begin
            n_aborted++;
            `uvm_info("SB", $sformatf("%s %s - not checked", what, res.convert2string()), UVM_MEDIUM)
            chk             = mc_check::type_id::create("chk");
            chk.aborted     = 1;
            chk.abort_state = res.abort_state;
            chk.abort_layer = res.abort_layer;
            check_ap.write(chk);
            return;
        end

        n_checked++;

        // latency stats
        lat_sum += res.latency;
        if (lat_min < 0 || res.latency < lat_min) lat_min = res.latency;
        if (res.latency > lat_max)                lat_max = res.latency;

        // 1. vs reference model
        foreach (res.logits[o])
            if (res.logits[o] != e.logits[o]) begin
                nbad++;
                diffs = {diffs, $sformatf("    logit[%0d]: dut=%0d model=%0d\n", o, res.logits[o], e.logits[o])};
            end
        if (res.pred != e.pred) begin
            nbad++;
            diffs = {diffs, $sformatf("    pred: dut=%0d model=%0d\n", res.pred, e.pred)};
        end

        // 2. dataset image: vs ref_logits.mem and the label
        if (e.ds_idx >= 0) begin
            int lbl = ds.labels[e.ds_idx];
            n_ds++;
            foreach (res.logits[o])
                if (res.logits[o] != ds.ref_logit(e.ds_idx, o)) begin
                    nbad++;
                    n_ds_ref_fail++;
                    diffs = {diffs, $sformatf("    logit[%0d]: dut=%0d ref_logits.mem=%0d\n",
                                              o, res.logits[o], ds.ref_logit(e.ds_idx, o))};
                end
            if (res.pred == lbl) n_ds_correct++;
            `uvm_info("SB", $sformatf("%s: pred=%0d label=%0d %s", what, res.pred, lbl,
                                      (res.pred == lbl) ? "(correct)" : "(misclassified)"), UVM_MEDIUM)
        end

        if (nbad == 0) begin
            `uvm_info("SB", $sformatf("%s PASS  pred=%0d  logits=[%s ]  %0d cycles",
                                      what, res.pred, res.logits2str(), res.latency), UVM_MEDIUM)
        end else begin
            n_fail++;
            `uvm_error("SB", $sformatf("%s FAIL\n%s    image:\n%s", what, diffs, mc_dataset::ascii(e.img)))
        end

        // verdict to coverage
        chk        = mc_check::type_id::create("chk");
        chk.src    = (e.ds_idx >= 0) ? SRC_DATASET : SRC_SYNTHETIC;
        chk.label  = (e.ds_idx >= 0) ? ds.labels[e.ds_idx] : -1;
        chk.pred   = res.pred;
        chk.match  = (nbad == 0);
        chk.sat_lo = 0;
        chk.sat_hi = 0;
        foreach (res.logits[o]) begin
            if (res.logits[o] == -128) chk.sat_lo = 1;
            if (res.logits[o] ==  127) chk.sat_hi = 1;
        end
        check_ap.write(chk);
    endfunction

    function void check_phase(uvm_phase phase);
        if (exp_q.size() != 0)
            `uvm_error("SB", $sformatf("%0d image(s) started but never finished", exp_q.size()))
        if (n_checked == 0)
            `uvm_error("SB", "no images were checked")
    endfunction

    function void report_phase(uvm_phase phase);
        string s;
        s = $sformatf("\n==== SCOREBOARD: %0d images checked, %0d pass, %0d fail ====", n_checked, n_checked - n_fail, n_fail);
        if (n_ds > 0)
            s = {s, $sformatf("\n     MNIST accuracy vs labels: %0d/%0d   (logit mismatches vs ref_logits.mem: %0d)",
                              n_ds_correct, n_ds, n_ds_ref_fail)};
        if (n_checked > 0)
            s = {s, $sformatf("\n     latency per image: min %0d, max %0d, avg %0d cycles",
                              lat_min, lat_max, lat_sum / n_checked)};
        if (n_aborted > 0)
            s = {s, $sformatf("\n     inferences aborted by reset (not checked): %0d", n_aborted)};
        `uvm_info("SB", s, UVM_NONE)
    endfunction

endclass
