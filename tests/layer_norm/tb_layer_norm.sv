`timescale 1ns/1ps
// ============================================================================
// LayerNorm Testbench — Multi-Stage Streaming Interface
// ============================================================================
// Tests the redesigned layer_norm with streaming chunk I/O.
// Phase 1: C=96, gamma=1.0, beta=0.0  (same 4-row matrix as before)
// Phase 2: C=96, gamma=2.0, beta=0.0  (Row 2 data)
// Phase 3: C=96, gamma=1.0, beta=0.5  (Row 2 data)
// ============================================================================

module tb_layer_norm;

    localparam int DATA_W      = 8;
    localparam int CHUNK_SIZE  = 16;
    localparam int MAX_C       = 768;
    localparam int MAX_CHUNKS  = MAX_C / CHUNK_SIZE;
    localparam int C_96        = 96;
    localparam int CHUNKS_96   = C_96 / CHUNK_SIZE;   // 6
    localparam int C_192       = 192;
    localparam int CHUNKS_192  = C_192 / CHUNK_SIZE;  // 12
    localparam int NUM_ROWS    = 4;
    localparam int TOTAL_96    = 7;    // 4 base + 2 gamma/beta + 1 reserved
    localparam int TOTAL_192   = 1;

    // =========================================================================
    // DUT signals
    // =========================================================================
    logic                       clk, rst_n;
    logic [6:0]                 num_chunks;
    logic [15:0]                recip_c;
    logic [9:0]                 param_base_addr;
    logic                       chunk_valid;
    logic                       ready;
    logic signed [DATA_W-1:0]   chunk_in [CHUNK_SIZE];
    logic                       valid_out;
    logic signed [DATA_W-1:0]   data_out [CHUNK_SIZE];

    // Config port
    logic                       cfg_wen;
    logic [9:0]                 cfg_addr;
    logic signed [DATA_W-1:0]   cfg_gamma [CHUNK_SIZE];
    logic signed [DATA_W-1:0]   cfg_beta  [CHUNK_SIZE];

    // =========================================================================
    // DUT
    // =========================================================================
    layer_norm #(
        .DATA_W    (DATA_W),
        .CHUNK_SIZE(CHUNK_SIZE)
    ) dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .num_chunks     (num_chunks),
        .recip_c        (recip_c),
        .param_base_addr(param_base_addr),
        .chunk_valid    (chunk_valid),
        .ready          (ready),
        .chunk_in       (chunk_in),
        .valid_out      (valid_out),
        .data_out       (data_out),
        .cfg_wen        (cfg_wen),
        .cfg_addr       (cfg_addr),
        .cfg_gamma      (cfg_gamma),
        .cfg_beta       (cfg_beta)
    );

    // =========================================================================
    // Clock — 100 MHz
    // =========================================================================
    always #5 clk = ~clk;

    // =========================================================================
    // Test data
    // =========================================================================
    logic signed [DATA_W-1:0] matrix_96  [NUM_ROWS][C_96];
    logic signed [DATA_W-1:0] matrix_192 [1][C_192];

    // Output collection
    logic signed [DATA_W-1:0] out_96  [TOTAL_96][C_96];
    logic signed [DATA_W-1:0] out_192 [TOTAL_192][C_192];

    // Temp buffers for task calls (Max-sized for ModelSim compat)
    logic signed [DATA_W-1:0] tmp_src [MAX_C];
    logic signed [DATA_W-1:0] tmp_dst [MAX_C];

    // =========================================================================
    // Tasks
    // =========================================================================
    task automatic reset_dut();
        rst_n       = 1'b0;
        chunk_valid = 1'b0;
        cfg_wen     = 1'b0;
        for (int i = 0; i < CHUNK_SIZE; i++) chunk_in[i] = '0;
        repeat (4) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);
    endtask

    task automatic load_params(
        input int base,
        input int num_chunks,
        input logic signed [DATA_W-1:0] g_val,
        input logic signed [DATA_W-1:0] b_val
    );
        for (int c = 0; c < num_chunks; c++) begin
            @(negedge clk);
            cfg_wen  = 1'b1;
            cfg_addr = base + c;
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                cfg_gamma[i] = g_val;
                cfg_beta[i]  = b_val;
            end
        end
        @(negedge clk);
        cfg_wen = 1'b0;
    endtask

    // Generic stream task using max-sized arrays (ModelSim compat)
    task automatic stream_and_collect(
        input  int n_chunks,
        input  int reciprocal_c,
        input  int base_addr
    );
        // Uses module-level tmp_src (preloaded by caller) and writes to tmp_dst
        int chunks_sent, chunks_received;

        while (!ready) @(negedge clk);

        num_chunks      = n_chunks;
        recip_c         = reciprocal_c;
        param_base_addr = base_addr;
        chunks_sent     = 0;
        chunks_received = 0;

        fork
            begin
                while (chunks_sent < n_chunks) begin
                    @(negedge clk);
                    if (ready) begin
                        for (int i = 0; i < CHUNK_SIZE; i++)
                            chunk_in[i] = tmp_src[chunks_sent * CHUNK_SIZE + i];
                        chunk_valid = 1'b1;
                        chunks_sent++;
                    end else begin
                        chunk_valid = 1'b0;
                    end
                end
                @(negedge clk);
                chunk_valid = 1'b0;
            end
            begin
                while (chunks_received < n_chunks) begin
                    @(negedge clk);
                    if (valid_out) begin
                        for (int i = 0; i < CHUNK_SIZE; i++)
                            tmp_dst[chunks_received * CHUNK_SIZE + i] = data_out[i];
                        chunks_received++;
                    end
                end
            end
        join
    endtask

    // Print from tmp_dst
    task automatic print_tmp_dst(input string label, input int n);
        $write("%s: [", label);
        for (int c = 0; c < n; c++) begin
            if (c > 0) $write(", ");
            $write("%0d", tmp_dst[c]);
        end
        $display("]");
    endtask

    // =========================================================================
    // Matrix Init
    // =========================================================================
    task automatic init_test_data();
        // ---- C=96 rows (same as before) ----
        for (int i = 0; i < C_96; i++)
            matrix_96[0][i] = i[DATA_W-1:0];
        for (int i = 0; i < C_96; i++)
            matrix_96[1][i] = 8'sd42;
        for (int i = 0; i < C_96; i++)
            matrix_96[2][i] = (i % 2 == 0) ? 8'sd50 : -8'sd50;

        matrix_96[3][ 0] =  10; matrix_96[3][ 1] = -20; matrix_96[3][ 2] =  30; matrix_96[3][ 3] = -40;
        matrix_96[3][ 4] =  50; matrix_96[3][ 5] = -60; matrix_96[3][ 6] =  70; matrix_96[3][ 7] = -80;
        matrix_96[3][ 8] =  15; matrix_96[3][ 9] = -25; matrix_96[3][10] =  35; matrix_96[3][11] = -45;
        matrix_96[3][12] =  55; matrix_96[3][13] = -65; matrix_96[3][14] =  75; matrix_96[3][15] = -85;
        matrix_96[3][16] =  12; matrix_96[3][17] = -22; matrix_96[3][18] =  32; matrix_96[3][19] = -42;
        matrix_96[3][20] =  52; matrix_96[3][21] = -62; matrix_96[3][22] =  72; matrix_96[3][23] = -82;
        matrix_96[3][24] =   5; matrix_96[3][25] = -15; matrix_96[3][26] =  25; matrix_96[3][27] = -35;
        matrix_96[3][28] =  45; matrix_96[3][29] = -55; matrix_96[3][30] =  65; matrix_96[3][31] = -75;
        matrix_96[3][32] =  11; matrix_96[3][33] = -21; matrix_96[3][34] =  31; matrix_96[3][35] = -41;
        matrix_96[3][36] =  51; matrix_96[3][37] = -61; matrix_96[3][38] =  71; matrix_96[3][39] = -81;
        matrix_96[3][40] =   8; matrix_96[3][41] = -18; matrix_96[3][42] =  28; matrix_96[3][43] = -38;
        matrix_96[3][44] =  48; matrix_96[3][45] = -58; matrix_96[3][46] =  68; matrix_96[3][47] = -78;
        matrix_96[3][48] =  13; matrix_96[3][49] = -23; matrix_96[3][50] =  33; matrix_96[3][51] = -43;
        matrix_96[3][52] =  53; matrix_96[3][53] = -63; matrix_96[3][54] =  73; matrix_96[3][55] = -83;
        matrix_96[3][56] =   7; matrix_96[3][57] = -17; matrix_96[3][58] =  27; matrix_96[3][59] = -37;
        matrix_96[3][60] =  47; matrix_96[3][61] = -57; matrix_96[3][62] =  67; matrix_96[3][63] = -77;
        matrix_96[3][64] =   9; matrix_96[3][65] = -19; matrix_96[3][66] =  29; matrix_96[3][67] = -39;
        matrix_96[3][68] =  49; matrix_96[3][69] = -59; matrix_96[3][70] =  69; matrix_96[3][71] = -79;
        matrix_96[3][72] =  14; matrix_96[3][73] = -24; matrix_96[3][74] =  34; matrix_96[3][75] = -44;
        matrix_96[3][76] =  54; matrix_96[3][77] = -64; matrix_96[3][78] =  74; matrix_96[3][79] = -84;
        matrix_96[3][80] =   6; matrix_96[3][81] = -16; matrix_96[3][82] =  26; matrix_96[3][83] = -36;
        matrix_96[3][84] =  46; matrix_96[3][85] = -56; matrix_96[3][86] =  66; matrix_96[3][87] = -76;
        matrix_96[3][88] =   4; matrix_96[3][89] = -14; matrix_96[3][90] =  24; matrix_96[3][91] = -34;
        matrix_96[3][92] =  44; matrix_96[3][93] = -54; matrix_96[3][94] =  64; matrix_96[3][95] = -74;

        // ---- C=192 row: ramp 0..127, -128..-65  (wraps in INT8) ----
        for (int i = 0; i < C_192; i++)
            matrix_192[0][i] = i[DATA_W-1:0];  // wraps at 128 → -128
    endtask

    // =========================================================================
    // Main Test
    // =========================================================================
    initial begin
        clk = 1'b0;
        init_test_data();
        reset_dut();

        // ==============================================================
        // Load gamma/beta params into BRAM:
        //   Base 0:   C=96,  gamma=1.0, beta=0.0  (6 chunks)
        //   Base 6:   C=96,  gamma=2.0, beta=0.0  (6 chunks)
        //   Base 12:  C=96,  gamma=1.0, beta=0.5  (6 chunks)
        //   Base 18:  C=192, gamma=1.0, beta=0.0  (12 chunks)
        // ==============================================================
        $display("Loading gamma/beta parameters into BRAM...");
        load_params(0,  CHUNKS_96,  8'sd16, 8'sd0);
        load_params(6,  CHUNKS_96,  8'sd32, 8'sd0);
        load_params(12, CHUNKS_96,  8'sd16, 8'sd8);
        load_params(18, CHUNKS_192, 8'sd16, 8'sd0);

        // ==============================================================
        // PHASE 1: C=96, gamma=1.0, beta=0.0
        // ==============================================================
        $display("");
        $display("==============================================");
        $display("  PHASE 1: C=96, gamma=1.0, beta=0.0");
        $display("==============================================");
        for (int r = 0; r < NUM_ROWS; r++) begin
            $display("[T=%0t] Phase1 row %0d ...", $time, r);
            for (int i = 0; i < C_96; i++) tmp_src[i] = matrix_96[r][i];
            stream_and_collect(CHUNKS_96, 683, 0);
            for (int i = 0; i < C_96; i++) out_96[r][i] = tmp_dst[i];
        end
        $display("");
        $display("--- PHASE 1 OUTPUT (C=96) ---");
        for (int r = 0; r < NUM_ROWS; r++) begin
            for (int i = 0; i < C_96; i++) tmp_dst[i] = out_96[r][i];
            print_tmp_dst($sformatf("Row %0d", r), C_96);
        end

        // ==============================================================
        // PHASE 2: C=96, gamma=2.0, beta=0.0 (Row 2)
        // ==============================================================
        $display("");
        $display("==============================================");
        $display("  PHASE 2: C=96, gamma=2.0, beta=0.0");
        $display("==============================================");
        for (int i = 0; i < C_96; i++) tmp_src[i] = matrix_96[2][i];
        stream_and_collect(CHUNKS_96, 683, 6);
        for (int i = 0; i < C_96; i++) out_96[4][i] = tmp_dst[i];
        $display("");
        $display("--- PHASE 2 OUTPUT ---");
        print_tmp_dst("Row 4", C_96);

        // ==============================================================
        // PHASE 3: C=96, gamma=1.0, beta=0.5 (Row 2)
        // ==============================================================
        $display("");
        $display("==============================================");
        $display("  PHASE 3: C=96, gamma=1.0, beta=0.5");
        $display("==============================================");
        for (int i = 0; i < C_96; i++) tmp_src[i] = matrix_96[2][i];
        stream_and_collect(CHUNKS_96, 683, 12);
        for (int i = 0; i < C_96; i++) out_96[5][i] = tmp_dst[i];
        $display("");
        $display("--- PHASE 3 OUTPUT ---");
        print_tmp_dst("Row 5", C_96);

        // ==============================================================
        // PHASE 4: C=192, gamma=1.0, beta=0.0 (ramp row)
        // ==============================================================
        $display("");
        $display("==============================================");
        $display("  PHASE 4: C=192, gamma=1.0, beta=0.0");
        $display("==============================================");
        $display("[T=%0t] Phase4 C=192 ramp ...", $time);
        for (int i = 0; i < C_192; i++) tmp_src[i] = matrix_192[0][i];
        stream_and_collect(CHUNKS_192, 341, 18);
        for (int i = 0; i < C_192; i++) out_192[0][i] = tmp_dst[i];
        $display("");
        $display("--- PHASE 4 OUTPUT (C=192) ---");
        print_tmp_dst("Row 192", C_192);

        // ==============================================================
        $display("");
        $display("==============================================");
        $display("  ALL PHASES COMPLETE");
        $display("==============================================");
        $finish;
    end

    // Timeout
    initial begin
        #1_000_000;
        $display("FAIL: TIMEOUT");
        $fatal(1);
    end
endmodule

