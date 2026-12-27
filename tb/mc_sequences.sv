// -----------------------------------------------------------------------
// mc_sequences.sv - image sequences
// -----------------------------------------------------------------------
class mc_base_seq extends uvm_sequence #(mc_image_item);
    `uvm_object_utils(mc_base_seq)

    int unsigned num_items = 5;

    function new(string name = "mc_base_seq");
        super.new(name);
    endfunction

    // send a fixed image
    task send_image(image_t im, string kind, int src_idx = -1);
        mc_image_item it = mc_image_item::type_id::create(kind);
        start_item(it);
        if (!it.randomize(gap_cycles)) `uvm_fatal("RAND", "gap randomize failed")
        it.set_image(im);
        it.kind    = kind;
        it.src_idx = src_idx;
        finish_item(it);
    endtask
endclass


// MNIST images from image.mem - the same stimulus tb_microcnn.v used.
// first/count select a range; count < 0 means "to the end".
class mc_mnist_seq extends mc_base_seq;
    `uvm_object_utils(mc_mnist_seq)

    int first = 0;
    int count = -1;

    function new(string name = "mc_mnist_seq");
        super.new(name);
    endfunction

    task body();
        mc_dataset ds   = mc_dataset::get();
        int        last = (count < 0) ? ds.size() - 1 : first + count - 1;
        if (first < 0 || last >= ds.size())
            `uvm_fatal("SEQ", $sformatf("image range %0d..%0d outside dataset of %0d", first, last, ds.size()))
        for (int i = first; i <= last; i++)
            send_image(ds.images[i], "mnist", i);
    endtask
endclass


// Fully random int8 pixels (noise images)
class mc_random_seq extends mc_base_seq;
    `uvm_object_utils(mc_random_seq)

    function new(string name = "mc_random_seq");
        super.new(name);
    endfunction

    task body();
        repeat (num_items) begin
            mc_image_item it = mc_image_item::type_id::create("random");
            start_item(it);
            if (!it.randomize()) `uvm_fatal("RAND", "image randomize failed")
            it.kind = "random";
            finish_item(it);
        end
    endtask
endclass


// MNIST-like: mostly black background (-128) with ~20% bright-ish pixels
class mc_sparse_seq extends mc_base_seq;
    `uvm_object_utils(mc_sparse_seq)

    function new(string name = "mc_sparse_seq");
        super.new(name);
    endfunction

    task body();
        repeat (num_items) begin
            mc_image_item it = mc_image_item::type_id::create("sparse");
            start_item(it);
            if (!it.randomize() with {
                    foreach (pix[i]) pix[i] dist { -128 := 80, [0:127] :/ 20 };
                })
                `uvm_fatal("RAND", "image randomize failed")
            it.kind = "sparse";
            finish_item(it);
        end
    endtask
endclass


// Directed corner images
class mc_corner_seq extends mc_base_seq;
    `uvm_object_utils(mc_corner_seq)

    function new(string name = "mc_corner_seq");
        super.new(name);
    endfunction

    task body();
        image_t im;
        mc_dataset ds = mc_dataset::get();

        foreach (im[i]) im[i] = -128;                   send_image(im, "all_black");
        foreach (im[i]) im[i] =  127;                   send_image(im, "all_white");
        foreach (im[i]) im[i] = 0;                      send_image(im, "all_zero");

        foreach (im[i]) im[i] = (((i / IMG_W) + (i % IMG_W)) % 2) ? 127 : -128;
        send_image(im, "checkerboard");

        foreach (im[i]) im[i] = ((i / IMG_W) % 4 < 2) ? 127 : -128;
        send_image(im, "h_stripes");

        foreach (im[i]) im[i] = ((i % IMG_W) % 4 < 2) ? 127 : -128;
        send_image(im, "v_stripes");

        foreach (im[i]) im[i] = -128;
        im[14*IMG_W + 14] = 127;
        send_image(im, "single_pixel");

        // border pixels only - exercises the first/last conv windows
        foreach (im[i]) im[i] = ((i / IMG_W) == 0 || (i / IMG_W) == IMG_W-1 ||
                                 (i % IMG_W) == 0 || (i % IMG_W) == IMG_W-1) ? 127 : -128;
        send_image(im, "border");

        // photographic negative of the first MNIST image
        foreach (im[i]) im[i] = -1 - ds.images[0][i];
        send_image(im, "inverted_mnist0");
    endtask
endclass


// Images that drive an fc logit into the int8 clamp (127 or -128). No MNIST,
// random or corner image does, so cp_sat_hi / cp_sat_lo stayed at 0%.
// The images are made offline by tools/gen_sat_images.py (hill-climbing on
// MNIST images with a port of micro_cnn.c); +SAT_FILE=<path> overrides.
class mc_sat_seq extends mc_base_seq;
    `uvm_object_utils(mc_sat_seq)

    string fname = "mem/sat_images.mem";

    function new(string name = "mc_sat_seq");
        super.new(name);
    endfunction

    task body();
        mc_dataset ds = mc_dataset::get();
        int        q[$];
        int        n;

        void'($value$plusargs("SAT_FILE=%s", fname));
        mc_mem_reader::read_hex(fname, 16, q);
        if (q.size() == 0 || q.size() % IMG_PIX != 0)
            `uvm_fatal("SEQ", $sformatf("%s has %0d values, not a multiple of %0d - run tools/gen_sat_images.py",
                                        fname, q.size(), IMG_PIX))
        n = q.size() / IMG_PIX;

        for (int k = 0; k < n; k++) begin
            image_t im;
            int     lg[N_CLASSES];
            bit     sat;
            foreach (im[p]) im[p] = pix_t'(q[k*IMG_PIX + p]);

            // the stimulus is only useful if it really clamps - say so if not
            void'(ds.model.predict(im, lg));
            sat = 0;
            foreach (lg[o]) if (lg[o] == 127 || lg[o] == -128) sat = 1;
            if (!sat)
                `uvm_warning("SEQ", $sformatf("%s image %0d clamps no logit per the reference model - regenerate it", fname, k))

            send_image(im, $sformatf("saturating%0d", k));
        end
    endtask
endclass


// Resets the DUT in the middle of an inference - once in every busy FSM
// state and in every layer - and follows each with a full inference that
// must still be correct. Covers micro_cnn's reset transitions (state and
// layer FSMs), which a reset only at power-on never reaches.
class mc_reset_seq extends mc_base_seq;
    `uvm_object_utils(mc_reset_seq)

    function new(string name = "mc_reset_seq");
        super.new(name);
    endfunction

    task body();
        mc_dataset ds = mc_dataset::get();
        // {FSM state to reset in, layer: 0 conv1, 1 conv2, 2 fc}
        int targets[10][2] = '{
            '{ST_GA,   0}, '{ST_GB,   0}, '{ST_CLR,    0}, '{ST_STREAM, 0}, '{ST_POST,   0},
            '{ST_POOL, 0}, '{ST_GA,   1}, '{ST_POOL,   1}, '{ST_STREAM, 2}, '{ST_ARGMAX, 2}
        };

        foreach (targets[t]) begin
            mc_image_item it;
            int img = t % ds.size();
            int nxt = (t + 1) % ds.size();

            // 1. start an inference and reset the DUT partway through
            it = mc_image_item::type_id::create("abort");
            start_item(it);
            if (!it.randomize(gap_cycles)) `uvm_fatal("RAND", "gap randomize failed")
            it.set_image(ds.images[img]);
            it.kind        = "abort";
            it.src_idx     = img;
            it.abort_state = targets[t][0];
            it.abort_layer = targets[t][1];
            finish_item(it);

            // 2. the next full inference must be correct (checked as usual)
            send_image(ds.images[nxt], "after_reset", nxt);
        end
    endtask
endclass


// Everything
class mc_regress_seq extends mc_base_seq;
    `uvm_object_utils(mc_regress_seq)

    function new(string name = "mc_regress_seq");
        super.new(name);
    endfunction

    task body();
        mc_mnist_seq  mnist_seq  = mc_mnist_seq ::type_id::create("mnist_seq");
        mc_corner_seq corner_seq = mc_corner_seq::type_id::create("corner_seq");
        mc_random_seq random_seq = mc_random_seq::type_id::create("random_seq");
        mc_sparse_seq sparse_seq = mc_sparse_seq::type_id::create("sparse_seq");
        mc_sat_seq    sat_seq    = mc_sat_seq   ::type_id::create("sat_seq");
        mc_reset_seq  reset_seq  = mc_reset_seq ::type_id::create("reset_seq");

        random_seq.num_items = num_items;
        sparse_seq.num_items = num_items;

        mnist_seq .start(m_sequencer, this);
        corner_seq.start(m_sequencer, this);
        random_seq.start(m_sequencer, this);
        sparse_seq.start(m_sequencer, this);
        sat_seq   .start(m_sequencer, this);
        reset_seq .start(m_sequencer, this);
    endtask
endclass
