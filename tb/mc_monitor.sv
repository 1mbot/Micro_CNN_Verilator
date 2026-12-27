// -----------------------------------------------------------------------
// mc_monitor.sv - passive observer of the DUT pins
//
//   in_ap  : on an accepted start, the image as written through img_we
//            (rebuilt from the pins, independent of the driver)
//   out_ap : on done, logits / pred / latency; or, if reset arrives first,
//            an 'aborted' result with the FSM state that was interrupted
// -----------------------------------------------------------------------
class mc_monitor extends uvm_monitor;
    `uvm_component_utils(mc_monitor)

    mc_vif_t vif;

    uvm_analysis_port #(mc_image_item) in_ap;
    uvm_analysis_port #(mc_result)     out_ap;

    function new(string name, uvm_component parent);
        super.new(name, parent);
        in_ap  = new("in_ap",  this);
        out_ap = new("out_ap", this);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db #(mc_vif_t)::get(this, "", "vif", vif))
            `uvm_fatal("NOVIF", "mc_vif_t not found in config_db")
    endfunction

    longint  cycle     = 0;
    longint  start_cyc = 0;
    bit      in_flight = 0;   // start accepted, done not seen yet

    task run_phase(uvm_phase phase);
        fork
            watch_pins();
            watch_reset();
        join
    endtask

    // A reset while an inference is running aborts it: report that on
    // out_ap so the scoreboard drops the pending expectation. dbg_state is
    // read in the same time step as the reset edge, before the DUT's
    // nonblocking update to S_IDLE, so it is the state that was interrupted.
    task watch_reset();
        forever begin
            @(posedge vif.reset);
            if (in_flight) begin
                mc_result res = mc_result::type_id::create("mon_abort");
                res.aborted     = 1;
                res.abort_state = vif.dbg_state;
                res.abort_layer = vif.dbg_layer;
                res.latency     = cycle - start_cyc;
                in_flight       = 0;
                `uvm_info("MON", res.convert2string(), UVM_HIGH)
                out_ap.write(res);
            end
        end
    endtask

    task watch_pins();
        image_t  shadow;          // DUT image memory as seen from the pins

        foreach (shadow[i]) shadow[i] = 0;

        forever begin
            @(posedge vif.clk);
            cycle++;

            if (vif.reset === 1'b1) continue;

            if (vif.img_we === 1'b1)
                shadow[vif.img_addr] = vif.img_data;

            // start is accepted only when idle
            if (vif.start === 1'b1 && vif.busy === 1'b0) begin
                mc_image_item it = mc_image_item::type_id::create("mon_img");
                it.set_image(shadow);
                it.kind = "observed";
                start_cyc = cycle;
                in_flight = 1;
                in_ap.write(it);
            end

            if (vif.done === 1'b1) begin
                mc_result res = mc_result::type_id::create("mon_res");
                for (int o = 0; o < N_CLASSES; o++)
                    res.logits[o] = $signed(vif.logits_flat[o*8 +: 8]);
                res.pred    = vif.pred;
                res.latency = cycle - start_cyc;
                in_flight   = 0;
                `uvm_info("MON", res.convert2string(), UVM_HIGH)
                out_ap.write(res);
            end
        end
    endtask

endclass
