// -----------------------------------------------------------------------
// mc_driver.sv - loads an image into the DUT and runs one inference
//
//   1. wait gap_cycles idle cycles
//   2. write the 784 pixels, one per cycle, on img_we/img_addr/img_data
//   3. pulse start for one cycle
//   4. wait for done (with a timeout), then take the next image
//      - or, for mc_reset_test items, reset the DUT mid-inference
// -----------------------------------------------------------------------
class mc_driver extends uvm_driver #(mc_image_item);
    `uvm_component_utils(mc_driver)

    mc_vif_t vif;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db #(mc_vif_t)::get(this, "", "vif", vif))
            `uvm_fatal("NOVIF", "mc_vif_t not found in config_db")
    endfunction

    task run_phase(uvm_phase phase);
        idle();
        do_reset(5);
        forever begin
            seq_item_port.get_next_item(req);
            `uvm_info("DRV", {"classifying ", req.convert2string()}, UVM_MEDIUM)
            drive_item(req);
            seq_item_port.item_done();
        end
    endtask

    task idle();
        vif.img_we   <= 1'b0;
        vif.img_addr <= '0;
        vif.img_data <= '0;
        vif.start    <= 1'b0;
    endtask

    task do_reset(int cycles);
        @(negedge vif.clk);
        vif.reset <= 1'b1;
        repeat (cycles) @(negedge vif.clk);
        vif.reset <= 1'b0;
    endtask

    task drive_item(mc_image_item it);
        int waited;

        repeat (it.gap_cycles) @(negedge vif.clk);

        // load image
        for (int i = 0; i < IMG_PIX; i++) begin
            @(negedge vif.clk);
            vif.img_we   <= 1'b1;
            vif.img_addr <= i[9:0];
            vif.img_data <= it.pix[i];
        end
        @(negedge vif.clk);
        vif.img_we <= 1'b0;

        // start
        vif.start <= 1'b1;
        @(negedge vif.clk);
        vif.start <= 1'b0;

        // mc_reset_test: cut the inference short instead of waiting for done
        if (it.abort_state >= 0) begin
            reset_in_state(it);
            return;
        end

        // wait for done
        waited = 0;
        while (vif.done !== 1'b1) begin
            @(posedge vif.clk);
            if (++waited > IMAGE_TIMEOUT_CYCLES)
                `uvm_fatal("TIMEOUT", $sformatf("no done %0d cycles after start for %s",
                                                IMAGE_TIMEOUT_CYCLES, it.convert2string()))
        end
        @(negedge vif.clk);
    endtask

    // Wait (at negedges) until the DUT FSM is in it.abort_state - and in
    // layer it.abort_layer, if given - then assert the async reset right
    // away. S_CLR lasts a single cycle, so there must be no extra delay here.
    task reset_in_state(mc_image_item it);
        int waited = 0;
        while (!(vif.dbg_state == it.abort_state &&
                 (it.abort_layer < 0 || vif.dbg_layer == it.abort_layer))) begin
            @(negedge vif.clk);
            if (++waited > IMAGE_TIMEOUT_CYCLES)
                `uvm_fatal("TIMEOUT", $sformatf("DUT never reached the reset point for %s", it.convert2string()))
        end
        `uvm_info("DRV", $sformatf("asserting reset in state %0d, layer %0d, %0d cycles after start",
                                   vif.dbg_state, vif.dbg_layer, waited), UVM_MEDIUM)
        vif.reset <= 1'b1;
        repeat (3) @(negedge vif.clk);
        vif.reset <= 1'b0;
        @(negedge vif.clk);
    endtask

endclass
