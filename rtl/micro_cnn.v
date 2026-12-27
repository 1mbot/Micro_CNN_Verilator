// -----------------------------------------------------------------------
// micro_cnn.v - MNIST micro-CNN inference engine built around the 4x4
//               systolic_array (plain Verilog-2001)
//
// This is the hardware version of the pipeline that tb_microcnn.v used to
// run in testbench code. The systolic array is reused unchanged; this
// module adds everything around it:
//
//   conv1 (1x28x28 -> 8x26x26, 3x3)  -> maxpool 2x2 -> 8x13x13
//   conv2 (8x13x13 -> 16x11x11, 3x3) -> maxpool 2x2 -> 16x5x5
//   fc    (400 -> 10)                -> argmax
//
// Every conv/fc layer is computed as tiles of C[4x4] = A[4xK] x B[Kx4]:
//   A row r = 4 output positions' input patches, minus the input zero point
//   B col c = 4 output channels' weights
// exactly as in tb_microcnn.v. After each tile the bias is added and the
// 32-bit sum is requantised to int8 with the gemmlowp/TFLite recipe from
// micro_cnn.c (bit-exact).
//
// Interface
//   img_we/img_addr/img_data : write the 784 int8 pixels (row-major y*28+x)
//                              while busy == 0
//   start                    : 1-cycle pulse, accepted when busy == 0
//   busy                     : high from the cycle after start until done
//   done                     : 1-cycle pulse; logits_flat / pred are valid
//                              from then until the next start
//   logits_flat[o*8 +: 8]    : int8 logit for class o
//   pred                     : argmax of the logits (lowest index on ties)
//
// Weights/biases live in internal ROMs loaded with $readmemh from the same
// .mem files tb_microcnn.v used (file names are parameters).
//
// Latency is about 137k clock cycles per image (dominated by tile loads).
// -----------------------------------------------------------------------
module micro_cnn #(
    parameter CONV1_W_FILE = "conv1_w.mem",
    parameter CONV1_B_FILE = "conv1_b.mem",
    parameter CONV2_W_FILE = "conv2_w.mem",
    parameter CONV2_B_FILE = "conv2_b.mem",
    parameter FC_W_FILE    = "fc_w.mem",
    parameter FC_B_FILE    = "fc_b.mem"
)(
    input                    clk,
    input                    reset,          // async, active high

    input                    img_we,
    input             [9:0]  img_addr,
    input      signed [7:0]  img_data,

    input                    start,
    output reg               busy,
    output reg               done,
    output            [79:0] logits_flat,
    output reg        [3:0]  pred
);

    localparam N    = 4;      // systolic array size
    localparam DW   = 16;     // array data width
    localparam AW   = 32;     // array accumulator width
    localparam KMAX = 400;    // longest reduction (fc)

    // quantisation constants - exact values from model_data.h
    localparam signed [31:0] CONV1_M0 = 32'sd2023435029;
    localparam signed [31:0] CONV2_M0 = 32'sd1672637759;
    localparam signed [31:0] FC_M0    = 32'sd1586550534;
    localparam [4:0]         CONV1_RSHIFT = 5'd9;    // CONV1_SHIFT = -9
    localparam [4:0]         CONV2_RSHIFT = 5'd8;    // CONV2_SHIFT = -8
    localparam [4:0]         FC_RSHIFT    = 5'd10;   // FC_SHIFT    = -10
    localparam signed [15:0] IN_ZP        = -16'sd128;  // same for all layers
    localparam signed [31:0] CONV_OUT_ZP  = -32'sd128;
    localparam signed [31:0] FC_OUT_ZP    = -32'sd8;

    localparam [3:0] S_IDLE   = 4'd0,
                     S_GA     = 4'd1,   // gather A tile (activations)
                     S_GB     = 4'd2,   // gather B tile (weights)
                     S_CLR    = 4'd3,   // clear array accumulators
                     S_STREAM = 4'd4,   // skewed feed through the array
                     S_POST   = 4'd5,   // bias + requantise + store 16 results
                     S_POOL   = 4'd6,   // 2x2 max pool
                     S_ARGMAX = 4'd7,
                     S_DONE   = 4'd8;

    // -------------------------------------------------------------------
    // Storage
    // -------------------------------------------------------------------
    reg signed [7:0]  img_mem [0:28*28-1];
    reg signed [7:0]  c1_mem  [0:8*26*26-1];
    reg signed [7:0]  p1_mem  [0:8*13*13-1];
    reg signed [7:0]  c2_mem  [0:16*11*11-1];
    reg signed [7:0]  p2_mem  [0:16*5*5-1];
    reg signed [7:0]  logit_r [0:9];

    // .mem files hold 16-bit sign-extended weights and 32-bit biases
    reg signed [15:0] c1w [0:8*9-1];
    reg signed [31:0] c1b [0:7];
    reg signed [15:0] c2w [0:16*72-1];
    reg signed [31:0] c2b [0:15];
    reg signed [15:0] fcw [0:400*10-1];
    reg signed [31:0] fcb [0:9];

    initial begin
        $readmemh(CONV1_W_FILE, c1w);
        $readmemh(CONV1_B_FILE, c1b);
        $readmemh(CONV2_W_FILE, c2w);
        $readmemh(CONV2_B_FILE, c2b);
        $readmemh(FC_W_FILE,    fcw);
        $readmemh(FC_B_FILE,    fcb);
    end

    // tile buffers: A row r at tA[r*KMAX + k], B element (k,c) at tB[k*N + c]
    reg signed [15:0] tA [0:N*KMAX-1];
    reg signed [15:0] tB [0:KMAX*N-1];

    // -------------------------------------------------------------------
    // Control state
    // -------------------------------------------------------------------
    reg [3:0] state;
    reg [1:0] layer;          // 0 conv1, 1 conv2, 2 fc
    reg [4:0] obase;          // first output channel of the tile
    reg [9:0] pbase;          // first output position of the tile
    reg [4:0] py, px;         // (row, col) of position pbase
    reg [1:0] g_r;            // gather row (S_GA) / column (S_GB)
    reg [9:0] g_k;            // gather reduction index
    reg [3:0] ch;             // g_k decomposed: ch*9 + kh*3 + kw
    reg [1:0] kh, kw;
    reg [9:0] t;              // stream step
    reg [3:0] p_idx;          // post index = r*4 + c
    reg       pool_sel;       // 0 pool1, 1 pool2
    reg [3:0] pch, pyo, pxo;  // pool output channel / row / col
    reg [1:0] sub;            // which of the 4 pool inputs
    reg signed [7:0] pmax;
    reg [3:0] am_i, am_best;

    reg                    sa_clr;
    reg  signed [N*DW-1:0] a_in_reg, b_in_reg;
    wire signed [N*N*AW-1:0] c_out_flat;

    // -------------------------------------------------------------------
    // Systolic array (unchanged). Accumulators are cleared before every
    // tile by pulsing its reset from a register.
    // -------------------------------------------------------------------
    wire sa_reset = reset | sa_clr;

    systolic_array #(
        .DATA_WIDTH (DW),
        .ACC_WIDTH  (AW),
        .N          (N)
    ) u_sa (
        .clk        (clk),
        .reset      (sa_reset),
        .a_in_flat  (a_in_reg),
        .b_in_flat  (b_in_reg),
        .c_out_flat (c_out_flat)
    );

    // -------------------------------------------------------------------
    // Per-layer parameters
    // -------------------------------------------------------------------
    reg [9:0]         L_K;      // reduction length
    reg [9:0]         L_NPOS;   // output positions per channel
    reg [4:0]         L_NOC;    // output channels
    reg [4:0]         L_IW;     // input width (= height)
    reg [9:0]         L_IWSQ;
    reg [4:0]         L_OW;     // output width (= height)
    reg [9:0]         L_OWSQ;
    reg               L_FC;
    reg signed [31:0] L_M0;
    reg [4:0]         L_RSH;
    reg signed [31:0] L_OUTZP;

    always @* begin
        case (layer)
            2'd0: begin
                L_K = 10'd9;   L_NPOS = 10'd676; L_NOC = 5'd8;
                L_IW = 5'd28;  L_IWSQ = 10'd784; L_OW = 5'd26; L_OWSQ = 10'd676;
                L_FC = 1'b0;   L_M0 = CONV1_M0;  L_RSH = CONV1_RSHIFT; L_OUTZP = CONV_OUT_ZP;
            end
            2'd1: begin
                L_K = 10'd72;  L_NPOS = 10'd121; L_NOC = 5'd16;
                L_IW = 5'd13;  L_IWSQ = 10'd169; L_OW = 5'd11; L_OWSQ = 10'd121;
                L_FC = 1'b0;   L_M0 = CONV2_M0;  L_RSH = CONV2_RSHIFT; L_OUTZP = CONV_OUT_ZP;
            end
            default: begin   // fc: one "position", the 400-feature vector
                L_K = 10'd400; L_NPOS = 10'd1;   L_NOC = 5'd10;
                L_IW = 5'd0;   L_IWSQ = 10'd0;   L_OW = 5'd0;  L_OWSQ = 10'd0;
                L_FC = 1'b1;   L_M0 = FC_M0;     L_RSH = FC_RSHIFT;    L_OUTZP = FC_OUT_ZP;
            end
        endcase
    end

    // -------------------------------------------------------------------
    // Gather A: tA[g_r][g_k] = in[ch][py_r+kh][px_r+kw] - IN_ZP
    //           (fc: in[g_k] - IN_ZP; rows past the last position are 0)
    // -------------------------------------------------------------------
    wire [9:0]  g_pos  = pbase + g_r;
    wire        g_pval = (g_pos < L_NPOS);
    wire [5:0]  g_pxs  = px + g_r;
    wire        g_wrap = (g_pxs >= L_OW);
    wire [4:0]  g_pxr  = g_wrap ? (g_pxs - L_OW) : g_pxs[4:0];
    wire [4:0]  g_pyr  = py + g_wrap;
    wire [12:0] g_aaddr = L_FC ? g_k
                               : (ch * L_IWSQ + (g_pyr + kh) * L_IW + (g_pxr + kw));

    reg signed [7:0] g_act;
    always @* begin
        case (layer)
            2'd0:    g_act = img_mem[g_aaddr];
            2'd1:    g_act = p1_mem[g_aaddr];
            default: g_act = p2_mem[g_aaddr];
        endcase
    end

    wire signed [15:0] g_act16 = {{8{g_act[7]}}, g_act};
    wire signed [15:0] g_aval  = g_pval ? (g_act16 - IN_ZP) : 16'sd0;

    // -------------------------------------------------------------------
    // Gather B: tB[g_k][g_r] = weight of output channel obase+g_r
    //   conv: w[o*K + k]  (layout [oc][ic][kh][kw])
    //   fc  : w[k*10 + o] (layout [in][out])
    // -------------------------------------------------------------------
    wire [4:0]  g_o     = obase + g_r;
    wire        g_oval  = (g_o < L_NOC);
    wire [12:0] g_waddr = L_FC ? (g_k * 10 + g_o) : (g_o * L_K + g_k);

    reg signed [15:0] g_w;
    always @* begin
        case (layer)
            2'd0:    g_w = c1w[g_waddr];
            2'd1:    g_w = c2w[g_waddr];
            default: g_w = fcw[g_waddr];
        endcase
    end

    wire signed [15:0] g_bval = g_oval ? g_w : 16'sd0;

    // -------------------------------------------------------------------
    // Stream: skewed feed, step t -> row r carries A[r][t-r],
    //                                 col c carries B[t-c][c]
    // -------------------------------------------------------------------
    reg signed [N*DW-1:0] a_next, b_next;
    integer si, sidx, tt;
    always @* begin
        a_next = {N*DW{1'b0}};
        b_next = {N*DW{1'b0}};
        tt = t;
        for (si = 0; si < N; si = si + 1) begin
            sidx = tt - si;
            if (sidx >= 0 && sidx < L_K) begin
                a_next[si*DW +: DW] = tA[si*KMAX + sidx];
                b_next[si*DW +: DW] = tB[sidx*N + si];
            end
        end
    end

    // -------------------------------------------------------------------
    // Post: C[r][c] + bias -> requantise -> store
    // -------------------------------------------------------------------
    wire [1:0]  p_r    = p_idx[3:2];
    wire [1:0]  p_c    = p_idx[1:0];
    wire [9:0]  p_pos  = pbase + p_r;
    wire        p_pval = (p_pos < L_NPOS);
    wire [5:0]  p_pxs  = px + p_r;
    wire        p_wrap = (p_pxs >= L_OW);
    wire [4:0]  p_pxr  = p_wrap ? (p_pxs - L_OW) : p_pxs[4:0];
    wire [4:0]  p_pyr  = py + p_wrap;
    wire [4:0]  p_o    = obase + p_c;
    wire        p_oval = (p_o < L_NOC);

    reg signed [31:0] p_bias;
    always @* begin
        case (layer)
            2'd0:    p_bias = c1b[p_o];
            2'd1:    p_bias = c2b[p_o];
            default: p_bias = fcb[p_o];
        endcase
    end

    wire signed [31:0] p_cacc  = $signed(c_out_flat[p_idx*AW +: AW]);
    wire signed [31:0] p_acc   = p_cacc + p_bias;
    wire signed [7:0]  p_q     = requant(p_acc, L_M0, L_RSH, L_OUTZP);
    wire [12:0]        p_oaddr = L_FC ? p_o : (p_o * L_OWSQ + p_pyr * L_OW + p_pxr);
    wire               post_we = (state == S_POST) && p_pval && p_oval;

    // -------------------------------------------------------------------
    // Max pool 2x2 stride 2, one input per cycle
    // -------------------------------------------------------------------
    wire [4:0] P_C   = pool_sel ? 5'd16  : 5'd8;
    wire [4:0] P_IW  = pool_sel ? 5'd11  : 5'd26;
    wire [9:0] P_ISQ = pool_sel ? 10'd121 : 10'd676;
    wire [4:0] P_OW  = pool_sel ? 5'd5   : 5'd13;
    wire [9:0] P_OSQ = pool_sel ? 10'd25  : 10'd169;

    wire [12:0] pl_raddr = pch * P_ISQ + ({pyo, 1'b0} + sub[1]) * P_IW + {pxo, 1'b0} + sub[0];
    wire [12:0] pl_waddr = pch * P_OSQ + pyo * P_OW + pxo;
    wire signed [7:0] pl_v  = pool_sel ? c2_mem[pl_raddr] : c1_mem[pl_raddr];
    wire signed [7:0] pl_mx = (sub == 2'd0 || pl_v > pmax) ? pl_v : pmax;
    wire              pool_we = (state == S_POOL) && (sub == 2'd3);

    // -------------------------------------------------------------------
    // Memory writes (no reset - RAM style)
    // -------------------------------------------------------------------
    always @(posedge clk) begin
        if (img_we)
            img_mem[img_addr] <= img_data;

        if (state == S_GA)
            tA[g_r*KMAX + g_k] <= g_aval;

        if (state == S_GB)
            tB[g_k*N + g_r] <= g_bval;

        if (post_we) begin
            case (layer)
                2'd0:    c1_mem[p_oaddr] <= p_q;
                2'd1:    c2_mem[p_oaddr] <= p_q;
                default: logit_r[p_o]    <= p_q;
            endcase
        end

        if (pool_we) begin
            if (pool_sel) p2_mem[pl_waddr] <= pl_mx;
            else          p1_mem[pl_waddr] <= pl_mx;
        end
    end

    // -------------------------------------------------------------------
    // Control FSM
    // -------------------------------------------------------------------
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state    <= S_IDLE;
            busy     <= 1'b0;
            done     <= 1'b0;
            pred     <= 4'd0;
            layer    <= 2'd0;
            obase    <= 5'd0;
            pbase    <= 10'd0;
            py       <= 5'd0;
            px       <= 5'd0;
            g_r      <= 2'd0;
            g_k      <= 10'd0;
            ch       <= 4'd0;
            kh       <= 2'd0;
            kw       <= 2'd0;
            t        <= 10'd0;
            p_idx    <= 4'd0;
            pool_sel <= 1'b0;
            pch      <= 4'd0;
            pyo      <= 4'd0;
            pxo      <= 4'd0;
            sub      <= 2'd0;
            pmax     <= 8'sd0;
            am_i     <= 4'd0;
            am_best  <= 4'd0;
            sa_clr   <= 1'b0;
            a_in_reg <= {N*DW{1'b0}};
            b_in_reg <= {N*DW{1'b0}};
        end else begin
            done   <= 1'b0;
            sa_clr <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        busy  <= 1'b1;
                        layer <= 2'd0;
                        obase <= 5'd0;
                        pbase <= 10'd0;
                        py    <= 5'd0;
                        px    <= 5'd0;
                        g_r   <= 2'd0;
                        g_k   <= 10'd0;
                        ch    <= 4'd0;
                        kh    <= 2'd0;
                        kw    <= 2'd0;
                        state <= S_GA;
                    end
                end

                // one A element per cycle; rows outer, k inner
                S_GA: begin
                    if (g_k == L_K - 1) begin
                        g_k <= 10'd0;
                        ch  <= 4'd0;
                        kh  <= 2'd0;
                        kw  <= 2'd0;
                        if (g_r == N-1) begin
                            g_r   <= 2'd0;
                            state <= S_GB;
                        end else begin
                            g_r <= g_r + 2'd1;
                        end
                    end else begin
                        g_k <= g_k + 10'd1;
                        if (kw == 2'd2) begin
                            kw <= 2'd0;
                            if (kh == 2'd2) begin
                                kh <= 2'd0;
                                ch <= ch + 4'd1;
                            end else begin
                                kh <= kh + 2'd1;
                            end
                        end else begin
                            kw <= kw + 2'd1;
                        end
                    end
                end

                // one B element per cycle; k outer, columns inner
                S_GB: begin
                    if (g_r == N-1) begin
                        g_r <= 2'd0;
                        if (g_k == L_K - 1) begin
                            g_k      <= 10'd0;
                            sa_clr   <= 1'b1;
                            a_in_reg <= {N*DW{1'b0}};
                            b_in_reg <= {N*DW{1'b0}};
                            state    <= S_CLR;
                        end else begin
                            g_k <= g_k + 10'd1;
                        end
                    end else begin
                        g_r <= g_r + 2'd1;
                    end
                end

                // array held in reset this cycle
                S_CLR: begin
                    t     <= 10'd0;
                    state <= S_STREAM;
                end

                // Step j is registered at the edge where t == j and is
                // consumed by the array one edge later. The last product
                // (A[3][K-1]*B[K-1][3] in PE(3,3)) lands at the edge where
                // t == K + 2N - 2, after which C is final.
                S_STREAM: begin
                    a_in_reg <= a_next;
                    b_in_reg <= b_next;
                    t        <= t + 10'd1;
                    if (t == L_K + 2*N - 2) begin
                        p_idx <= 4'd0;
                        state <= S_POST;
                    end
                end

                S_POST: begin
                    p_idx <= p_idx + 4'd1;
                    if (p_idx == 4'd15) begin
                        g_r <= 2'd0;
                        g_k <= 10'd0;
                        ch  <= 4'd0;
                        kh  <= 2'd0;
                        kw  <= 2'd0;
                        if (pbase + N < L_NPOS) begin
                            // next 4 positions, same channels
                            pbase <= pbase + N;
                            if (px + N >= L_OW) begin
                                px <= px + N - L_OW;
                                py <= py + 5'd1;
                            end else begin
                                px <= px + N;
                            end
                            state <= S_GA;
                        end else begin
                            pbase <= 10'd0;
                            px    <= 5'd0;
                            py    <= 5'd0;
                            if (obase + N < L_NOC) begin
                                // next 4 output channels
                                obase <= obase + N;
                                state <= S_GA;
                            end else begin
                                // layer finished
                                obase <= 5'd0;
                                if (layer == 2'd2) begin
                                    am_i    <= 4'd1;
                                    am_best <= 4'd0;
                                    state   <= S_ARGMAX;
                                end else begin
                                    pool_sel <= (layer == 2'd1);
                                    pch      <= 4'd0;
                                    pyo      <= 4'd0;
                                    pxo      <= 4'd0;
                                    sub      <= 2'd0;
                                    state    <= S_POOL;
                                end
                            end
                        end
                    end
                end

                S_POOL: begin
                    pmax <= pl_mx;
                    sub  <= sub + 2'd1;
                    if (sub == 2'd3) begin
                        if (pxo == P_OW - 1) begin
                            pxo <= 4'd0;
                            if (pyo == P_OW - 1) begin
                                pyo <= 4'd0;
                                if (pch == P_C - 1) begin
                                    pch   <= 4'd0;
                                    layer <= pool_sel ? 2'd2 : 2'd1;
                                    obase <= 5'd0;
                                    pbase <= 10'd0;
                                    px    <= 5'd0;
                                    py    <= 5'd0;
                                    g_r   <= 2'd0;
                                    g_k   <= 10'd0;
                                    ch    <= 4'd0;
                                    kh    <= 2'd0;
                                    kw    <= 2'd0;
                                    state <= S_GA;
                                end else begin
                                    pch <= pch + 4'd1;
                                end
                            end else begin
                                pyo <= pyo + 4'd1;
                            end
                        end else begin
                            pxo <= pxo + 4'd1;
                        end
                    end
                end

                // strict '>' keeps the lowest index on ties, like the C code
                S_ARGMAX: begin
                    if (logit_r[am_i] > logit_r[am_best])
                        am_best <= am_i;
                    if (am_i == 4'd9)
                        state <= S_DONE;
                    else
                        am_i <= am_i + 4'd1;
                end

                S_DONE: begin
                    pred  <= am_best;
                    done  <= 1'b1;
                    busy  <= 1'b0;
                    state <= S_IDLE;
                end
// VCS coverage off
                default: state <= S_IDLE;
// VCS coverage on
            endcase
        end
    end

    genvar gi;
    generate
        for (gi = 0; gi < 10; gi = gi + 1) begin : g_logits
            assign logits_flat[gi*8 +: 8] = logit_r[gi];
        end
    endgenerate

    // -------------------------------------------------------------------
    // Requantisation - bit-exact port of micro_cnn.c
    // (all layers of this model use a right shift, so no left-shift path)
    // -------------------------------------------------------------------

    // round(a * b / 2^31), saturating the single INT32_MIN^2 overflow
    function automatic signed [31:0] srdhm;
        input signed [31:0] a;
        input signed [31:0] b;
        reg   signed [63:0] ab, s, q;
        begin
            if (a == 32'sh80000000 && b == 32'sh80000000) begin
// VCS coverage off
                srdhm = 32'sh7fffffff;
// VCS coverage on
            end else begin
                ab = $signed({{32{a[31]}}, a}) * $signed({{32{b[31]}}, b});
                if (ab >= 0) s = ab + 64'sd1073741824;    // + (1 << 30)
                else         s = ab - 64'sd1073741823;    // + (1 - (1 << 30))
                // divide by 2^31 truncating toward zero (C '/' semantics)
                if (s >= 0) q = s >>> 31;
                else        q = -((-s) >>> 31);
                if (q > 64'sd2147483647)
// VCS coverage off
                    srdhm = 32'sh7fffffff;
// VCS coverage on
                else if (q < -64'sd2147483648)
// VCS coverage off
                    srdhm = 32'sh80000000;
// VCS coverage on
                else
                    srdhm = q[31:0];
            end
        end
    endfunction

    function automatic signed [31:0] rdbp;   // rounding_divide_by_pot
        input signed [31:0] x;
        input        [4:0]  e;
        reg   signed [31:0] mask, rem, thr;
        begin
            if (e == 5'd0) begin
// VCS coverage off
                rdbp = x;
// VCS coverage on
            end else begin
                mask = (32'sd1 <<< e) - 32'sd1;
                rem  = x & mask;
                thr  = (mask >>> 1) + ((x < 0) ? 32'sd1 : 32'sd0);
                rdbp = (x >>> e) + ((rem > thr) ? 32'sd1 : 32'sd0);
            end
        end
    endfunction

    function automatic signed [7:0] requant;
        input signed [31:0] acc;
        input signed [31:0] m0;
        input        [4:0]  rshift;
        input signed [31:0] out_zp;
        reg   signed [31:0] o;
        begin
            o = rdbp(srdhm(acc, m0), rshift) + out_zp;
            if (o < -32'sd128)     o = -32'sd128;
            else if (o > 32'sd127) o = 32'sd127;
            requant = o[7:0];
        end
    endfunction

endmodule
