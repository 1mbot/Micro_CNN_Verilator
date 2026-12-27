// -----------------------------------------------------------------------
// mc_ref_model.sv - bit-exact SystemVerilog port of micro_cnn.c
//
// conv1 -> maxpool -> conv2 -> maxpool -> fc -> argmax, with the same
// int32 accumulation and gemmlowp requantisation as the C reference.
// Weights are read from the same .mem files the DUT uses.
// -----------------------------------------------------------------------

// Reads a .mem file: one hex value per line, sign-extended from 'bits'.
class mc_mem_reader;

    static function void read_hex(string fname, int bits, ref int q[$]);
        int         fd;
        int         n;
        logic [31:0] v;

        q.delete();
        fd = $fopen(fname, "r");
        if (fd == 0)
            `uvm_fatal("MEM", $sformatf("cannot open '%s' - is the rtl link to \"Source Files\" present? (or set +define+MEM_DIR)", fname))

        while (1) begin
            n = $fscanf(fd, "%h", v);
            if (n != 1) break;          // EOF or non-hex text
            q.push_back(bits == 16 ? int'($signed(v[15:0])) : int'($signed(v)));
        end
        $fclose(fd);
    endfunction

    static function void read_expect(string fname, int bits, int expected, ref int q[$]);
        read_hex(fname, bits, q);
        if (expected > 0 && q.size() != expected)
            `uvm_fatal("MEM", $sformatf("'%s': read %0d values, expected %0d", fname, q.size(), expected))
    endfunction

endclass


class mc_ref_model;

    int c1w[$], c1b[$], c2w[$], c2b[$], fcw[$], fcb[$];

    function void load(string dir);
        mc_mem_reader::read_expect({dir, "conv1_w.mem"}, 16, 8*1*3*3,  c1w);
        mc_mem_reader::read_expect({dir, "conv1_b.mem"}, 32, 8,        c1b);
        mc_mem_reader::read_expect({dir, "conv2_w.mem"}, 16, 16*8*3*3, c2w);
        mc_mem_reader::read_expect({dir, "conv2_b.mem"}, 32, 16,       c2b);
        mc_mem_reader::read_expect({dir, "fc_w.mem"},    16, 400*10,   fcw);
        mc_mem_reader::read_expect({dir, "fc_b.mem"},    32, 10,       fcb);
    endfunction

    // ---------------- requantisation (mirrors gemmlowp / TFLite) --------

    static function int srdhm(int a, int b);       // sat_round_doubling_high_mul
        longint ab, nudge, r;
        if (a == int'(32'h8000_0000) && b == int'(32'h8000_0000))
            return int'(32'h7fff_ffff);
        ab    = longint'(a) * longint'(b);
        nudge = (ab >= 0) ? (longint'(1) <<< 30) : (longint'(1) - (longint'(1) <<< 30));
        r     = (ab + nudge) / (longint'(1) <<< 31);   // truncates toward zero, like C
        if (r > longint'(32'sh7fff_ffff)) return int'(32'h7fff_ffff);
        if (r < longint'(32'sh8000_0000)) return int'(32'h8000_0000);
        return int'(r);
    endfunction

    static function int rdbp(int x, int e);         // rounding_divide_by_pot
        int mask, rem, thr;
        if (e == 0) return x;
        mask = (1 << e) - 1;
        rem  = x & mask;
        thr  = (mask >>> 1) + ((x < 0) ? 1 : 0);
        return (x >>> e) + ((rem > thr) ? 1 : 0);
    endfunction

    static function int requantize(int acc, int m0, int shift, int out_zp);
        int left, right, x, o;
        left  = (shift > 0) ? shift : 0;
        right = (shift > 0) ? 0 : -shift;
        x     = left ? int'(longint'(acc) <<< left) : acc;
        o     = rdbp(srdhm(x, m0), right) + out_zp;
        if (o < -128) o = -128;
        if (o >  127) o =  127;
        return o;
    endfunction

    // ---------------- layers --------------------------------------------

    // valid (no-pad) conv. in: (ic,h,w), w: (oc,ic,k,k), out: (oc,oh,ow)
    static function void conv2d(ref int in_[], input int ic, int h, int w,
                                ref int wt[$], ref int bias[$],
                                input int oc, int k, int m0, int shift,
                                int in_zp, int out_zp, ref int out[]);
        int oh = h - k + 1;
        int ow = w - k + 1;
        out = new[oc * oh * ow];
        for (int o = 0; o < oc; o++)
            for (int i = 0; i < oh; i++)
                for (int j = 0; j < ow; j++) begin
                    int acc = bias[o];
                    for (int c = 0; c < ic; c++)
                        for (int kh = 0; kh < k; kh++)
                            for (int kw = 0; kw < k; kw++)
                                acc += wt[((o*ic + c)*k + kh)*k + kw] *
                                       (in_[(c*h + (i+kh))*w + (j+kw)] - in_zp);
                    out[(o*oh + i)*ow + j] = requantize(acc, m0, shift, out_zp);
                end
    endfunction

    // 2x2 stride-2 max pool. in: (c,h,w), out: (c,h/2,w/2)
    static function void maxpool2x2(ref int in_[], input int c, int h, int w, ref int out[]);
        int oh = h / 2;
        int ow = w / 2;
        out = new[c * oh * ow];
        for (int ch = 0; ch < c; ch++)
            for (int i = 0; i < oh; i++)
                for (int j = 0; j < ow; j++) begin
                    int m = in_[(ch*h + 2*i)*w + 2*j];
                    if (in_[(ch*h + 2*i    )*w + 2*j+1] > m) m = in_[(ch*h + 2*i    )*w + 2*j+1];
                    if (in_[(ch*h + 2*i + 1)*w + 2*j  ] > m) m = in_[(ch*h + 2*i + 1)*w + 2*j  ];
                    if (in_[(ch*h + 2*i + 1)*w + 2*j+1] > m) m = in_[(ch*h + 2*i + 1)*w + 2*j+1];
                    out[(ch*oh + i)*ow + j] = m;
                end
    endfunction

    // fully connected. in: (in_f), w: (in_f, out_f), out: (out_f)
    static function void dense(ref int in_[], input int in_f,
                               ref int wt[$], ref int bias[$],
                               input int out_f, int m0, int shift,
                               int in_zp, int out_zp, ref int out[]);
        out = new[out_f];
        for (int o = 0; o < out_f; o++) begin
            int acc = bias[o];
            for (int i = 0; i < in_f; i++)
                acc += wt[i*out_f + o] * (in_[i] - in_zp);
            out[o] = requantize(acc, m0, shift, out_zp);
        end
    endfunction

    // full inference: returns predicted class, fills logits
    function int predict(image_t img, output int logits[N_CLASSES]);
        int in0[], b1[], b2[], b3[], b4[], lg[];
        int best;

        in0 = new[IMG_PIX];
        foreach (img[i]) in0[i] = img[i];

        conv2d(in0, 1, 28, 28, c1w, c1b, 8, 3,
               CONV1_M0, CONV1_SHIFT, CONV1_IN_ZP, CONV1_OUT_ZP, b1);
        maxpool2x2(b1, 8, 26, 26, b2);
        conv2d(b2, 8, 13, 13, c2w, c2b, 16, 3,
               CONV2_M0, CONV2_SHIFT, CONV2_IN_ZP, CONV2_OUT_ZP, b3);
        maxpool2x2(b3, 16, 11, 11, b4);
        dense(b4, 400, fcw, fcb, 10,
              FC_M0, FC_SHIFT, FC_IN_ZP, FC_OUT_ZP, lg);

        best = 0;
        for (int i = 0; i < N_CLASSES; i++) begin
            logits[i] = lg[i];
            if (lg[i] > lg[best]) best = i;
        end
        return best;
    endfunction

endclass
