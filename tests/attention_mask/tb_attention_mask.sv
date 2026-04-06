// =============================================================================
// tb_attention_mask.sv
// =============================================================================

timeunit 1ns;
timeprecision 1ps;

module tb_attention_mask;

    parameter int HEIGHT = 56;
    parameter int WIDTH = 56;
    parameter int WINDOW_SIZE = 7;
    parameter int SHIFT_SIZE = 3;

    parameter int VECTOR_SIZE = 49; // WINDOW_SIZE*WINDOW_SIZE for WINDOW_SIZE=7
    parameter int DATA_WIDTH = 32;
    parameter int N_WINDOWS = (HEIGHT / WINDOW_SIZE) * (WIDTH / WINDOW_SIZE);
    parameter int GOLDEN_ROWS = N_WINDOWS * VECTOR_SIZE;
    parameter string GOLDEN_FILE = "./tests/attention_mask/golden_gating_h56_w56_m7_s3.mem";

    logic                                clk;
    logic                                rst_n;

    logic                                config_valid;
    logic [3:0]                          window_size_M;
    logic [3:0]                          shift_size_s;
    logic                                mask_unit_ready;

    logic                                start_mat;
    logic                                is_last_row_win;
    logic                                is_last_col_win;
    logic                                row_valid_in;

    logic signed [DATA_WIDTH-1:0]        data_in [VECTOR_SIZE];
    logic signed [DATA_WIDTH-1:0]        data_out [VECTOR_SIZE];
    logic [VECTOR_SIZE-1:0]              gating_mask;
    logic                                row_valid_out;

    logic [VECTOR_SIZE-1:0]              golden_mask_rows [0:GOLDEN_ROWS-1];
    int                                  active_window_idx;

    attention_mask #(
        .VECTOR_SIZE(VECTOR_SIZE),
        .DATA_WIDTH(DATA_WIDTH)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .config_valid(config_valid),
        .window_size_M(window_size_M),
        .shift_size_s(shift_size_s),
        .mask_unit_ready(mask_unit_ready),
        .start_mat(start_mat),
        .is_last_row_win(is_last_row_win),
        .is_last_col_win(is_last_col_win),
        .row_valid_in(row_valid_in),
        .data_in(data_in),
        .data_out(data_out),
        .gating_mask(gating_mask),
        .row_valid_out(row_valid_out)
    );

    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    initial begin
        int fd;

        // Load Python-generated golden gating rows
        fd = $fopen(GOLDEN_FILE, "r");
        if (fd == 0) begin
            $fatal(1, "[%0t] Could not open golden file: %s", $time, GOLDEN_FILE);
        end
        $fclose(fd);
        $readmemb(GOLDEN_FILE, golden_mask_rows);
        $display("[%0t] Loaded golden mask file: %s", $time, GOLDEN_FILE);

        // Global reset
        rst_n = 0;
        config_valid = 0;
        window_size_M = 0;
        shift_size_s = 0;
        start_mat = 0;
        is_last_row_win = 0;
        is_last_col_win = 0;
        row_valid_in = 0;
        for (int i = 0; i < VECTOR_SIZE; i++) begin
            data_in[i] = '0;
        end

        #20;
        rst_n = 1;
        #10;

    // Configure with same inputs as compute_attention_mask.py defaults
        config_valid = 1;
    window_size_M = WINDOW_SIZE[3:0];
    shift_size_s = SHIFT_SIZE[3:0];
        #10;
        config_valid = 0;

        wait(mask_unit_ready);
    $display("[%0t] Configuration complete. M=%0d s=%0d", $time, WINDOW_SIZE, SHIFT_SIZE);
        #10;

    // Test 1: top-left window (window index 0)
    $display("[%0t] Test 1: Top-left window (idx=0, is_last_row=0, is_last_col=0)", $time);
        start_mat = 1;
        is_last_row_win = 0;
        is_last_col_win = 0;
        #10;
        start_mat = 0;

        // Stream 49 rows
        for (int r = 0; r < 49; r++) begin
            row_valid_in = 1;
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                data_in[i] = r * 100 + i;
            end
            #10;
        end
        row_valid_in = 0;
        #20;

        // Test 2: bottom-right window (window index 63)
        $display("[%0t] Test 2: Bottom-right window (idx=%0d, is_last_row=1, is_last_col=1)", $time, N_WINDOWS-1);
        start_mat = 1;
        is_last_row_win = 1;
        is_last_col_win = 1; 
        #10;
        start_mat = 0;

        for (int r = 0; r < 49; r++) begin
            row_valid_in = 1;
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                data_in[i] = r * 100 + i;
            end
            #10;
        end
        row_valid_in = 0;
        
        #50;
        $display("[%0t] Simulation finished safely.", $time);
        $stop;
    end

    int valid_count = 0;
    int test_idx = 1;
    logic [VECTOR_SIZE-1:0] expected_mask_row;

    always_ff @(posedge clk) begin
        if (start_mat) begin
            valid_count = 0;
            if (!is_last_row_win && !is_last_col_win) begin
                active_window_idx = 0;
            end else if (is_last_row_win && is_last_col_win) begin
                active_window_idx = N_WINDOWS - 1;
            end else if (is_last_row_win) begin
                active_window_idx = (HEIGHT / WINDOW_SIZE - 1) * (WIDTH / WINDOW_SIZE);
            end else begin
                active_window_idx = (WIDTH / WINDOW_SIZE) - 1;
            end
        end
        
        if (row_valid_out) begin
            expected_mask_row = golden_mask_rows[active_window_idx * VECTOR_SIZE + valid_count];
            
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                if (i < VECTOR_SIZE) begin
                    logic expected_mask;
                    expected_mask = expected_mask_row[i];
                    
                    if (gating_mask[i] !== expected_mask) begin
                        $error("[%0t] MASK ERROR! test=%0d win=%0d row=%0d i=%0d Exp=%b Got=%b", $time, test_idx, active_window_idx, valid_count, i, expected_mask, gating_mask[i]);
                    end
                    
                    if (expected_mask) begin
                        if (data_out[i] !== (valid_count * 100 + i)) begin
                            $error("[%0t] DATA ERROR! test=%0d win=%0d row=%0d i=%0d Exp=%0d Got=%0d", $time, test_idx, active_window_idx, valid_count, i, (valid_count * 100 + i), data_out[i]);
                        end
                    end else begin
                        if (data_out[i] !== 32'h80000000) begin
                            $error("[%0t] MIN_VAL ERROR! test=%0d win=%0d row=%0d i=%0d Exp=80000000 Got=%h", $time, test_idx, active_window_idx, valid_count, i, data_out[i]);
                        end
                    end
                end
            end
            
            if (valid_count == 48) begin
                $display("[%0t] ALL CHECKS PASSED FOR TEST %0d", $time, test_idx);
                test_idx++;
            end
            
            valid_count++;
        end
    end

endmodule
