// -----------------------------------------------------------------------
// mc_items.sv - transactions
//
// mc_image_item : one image to classify (stimulus, and what the monitor
//                 reconstructs from the img_we writes)
// mc_result     : what the DUT produced on done
// mc_check      : scoreboard verdict, sent on to coverage
// -----------------------------------------------------------------------
class mc_image_item extends uvm_sequence_item;
    `uvm_object_utils(mc_image_item)

    rand pix_t   pix[IMG_PIX];
    string       kind    = "random";   // mnist / random / sparse / corner name
    int          src_idx = -1;         // dataset index for mnist images

    // idle cycles the driver waits before loading this image
    rand int unsigned gap_cycles;
    constraint c_gap { gap_cycles inside {[0:20]}; }

    // mc_reset_test: if abort_state >= 0, the driver resets the DUT as soon
    // as its FSM reaches abort_state (in layer abort_layer, if >= 0) instead
    // of waiting for done
    int          abort_state = -1;
    int          abort_layer = -1;

    function new(string name = "mc_image_item");
        super.new(name);
    endfunction

    function void set_image(image_t im);
        foreach (im[i]) pix[i] = im[i];
    endfunction

    function image_t get_image();
        image_t im;
        foreach (im[i]) im[i] = pix[i];
        return im;
    endfunction

    function string convert2string();
        string s = (src_idx >= 0) ? $sformatf("%s image #%0d", kind, src_idx) : $sformatf("%s image", kind);
        if (abort_state >= 0)
            s = {s, $sformatf(" (reset in state %0d, layer %0d)", abort_state, abort_layer)};
        return s;
    endfunction
endclass


class mc_result extends uvm_sequence_item;
    `uvm_object_utils(mc_result)

    int logits[N_CLASSES];
    int pred;
    int latency;          // cycles from start accepted to done

    // reset arrived before done: no logits, just where the FSM was
    bit aborted;
    int abort_state = -1;
    int abort_layer = -1;

    function new(string name = "mc_result");
        super.new(name);
    endfunction

    function string logits2str();
        string s = "";
        foreach (logits[i]) s = {s, $sformatf(" %4d", logits[i])};
        return s;
    endfunction

    function string convert2string();
        if (aborted)
            return $sformatf("aborted by reset in state %0d, layer %0d, %0d cycles after start",
                             abort_state, abort_layer, latency);
        return $sformatf("pred=%0d logits=[%s ] latency=%0d", pred, logits2str(), latency);
    endfunction
endclass


typedef enum { SRC_DATASET, SRC_SYNTHETIC } img_src_e;

class mc_check extends uvm_object;
    `uvm_object_utils(mc_check)

    img_src_e src;
    int       label = -1;      // dataset only
    int       pred;
    bit       match;           // DUT == reference model
    bit       sat_lo, sat_hi;  // some logit clamped at -128 / 127
    bit       aborted;         // inference cut short by reset (mc_reset_test)
    int       abort_state = -1, abort_layer = -1;

    function new(string name = "mc_check");
        super.new(name);
    endfunction
endclass
