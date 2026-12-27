// -----------------------------------------------------------------------
// mc_dataset.sv - the MNIST test set used by tb_microcnn.v
//
//   image.mem      : N images x 784 int8 pixels (16-bit sign-extended)
//   test_labels.mem: N true labels
//   ref_logits.mem : N x 10 int8 logits from the C reference (micro_cnn.c)
//
// Loaded once and shared (singleton): mc_dataset::get().
// Also owns the reference model, since that needs the same files.
// -----------------------------------------------------------------------
class mc_dataset;

    static local mc_dataset m_inst;

    image_t      images[$];
    int          labels[$];
    int          ref_logits[$];     // flat: [img*10 + class]
    mc_ref_model model;

    static function mc_dataset get();
        if (m_inst == null) begin
            m_inst = new();
            m_inst.load(`MEM_DIR);
        end
        return m_inst;
    endfunction

    function int size();
        return images.size();
    endfunction

    local function void load(string dir);
        int q[$];
        int n;

        mc_mem_reader::read_hex({dir, "image.mem"}, 16, q);
        if (q.size() == 0 || q.size() % IMG_PIX != 0)
            `uvm_fatal("DATA", $sformatf("image.mem has %0d values, not a multiple of %0d", q.size(), IMG_PIX))
        n = q.size() / IMG_PIX;

        for (int i = 0; i < n; i++) begin
            image_t im;
            foreach (im[p]) im[p] = pix_t'(q[i*IMG_PIX + p]);
            images.push_back(im);
        end

        mc_mem_reader::read_expect({dir, "test_labels.mem"}, 16, n,             labels);
        mc_mem_reader::read_expect({dir, "ref_logits.mem"},  16, n * N_CLASSES, ref_logits);

        model = new();
        model.load(dir);

        `uvm_info("DATA", $sformatf("loaded %0d MNIST images, labels and reference logits from %s", n, dir), UVM_LOW)
    endfunction

    // index of an identical dataset image, or -1
    function int find(const ref image_t im);
        foreach (images[i])
            if (images[i] == im) return i;
        return -1;
    endfunction

    function int ref_logit(int img, int cls);
        return ref_logits[img*N_CLASSES + cls];
    endfunction

    // 28x28 ASCII picture for messages: ' ' . + # from dark to bright
    static function string ascii(const ref image_t im);
        string s = "";
        for (int y = 0; y < IMG_W; y++) begin
            s = {s, "      |"};
            for (int x = 0; x < IMG_W; x++) begin
                pix_t  p = im[y*IMG_W + x];
                string c;
                if      (p < -64) c = " ";
                else if (p < 0)   c = ".";
                else if (p < 64)  c = "+";
                else              c = "#";
                s = {s, c};
            end
            s = {s, "|\n"};
        end
        return s;
    endfunction

endclass
