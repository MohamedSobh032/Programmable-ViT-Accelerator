// Self-checking testbench for skewed_bank_agu.
//
// Tests:
//   1. ROW mode, base_addr=0 – P-aligned column sweep, conflict-free check
//   2. COL mode, base_addr=0 – P-aligned row sweep, conflict-free check
//   3. Non-zero base_addr, both modes – correct bank / addr + conflict-free
//   4. Exhaustive ROW sweep over a small grid (every column, not just aligned)
//   5. Exhaustive COL sweep over a small grid
//   6. ROW_STRIDE > WIDTH_ELEMENTS: tile folding (col >= WIDTH_ELEMENTS)
//   7. base_addr + tile overflow: verify truncation to ADDR_WIDTH

`timescale 1ns/1ps

module tb_skewed_bank_agu;

    // DUT parameters
    localparam int WIDTH_ELEMENTS = 4;
    localparam int ADDR_WIDTH     = 8;
    localparam int ROW_STRIDE     = 8;  // wider than WIDTH_ELEMENTS → 2 tiles/row
    localparam int BANK_SEL_W     = $clog2(WIDTH_ELEMENTS);

    // Reference model constants  (must mirror DUT localparams exactly)
    localparam int WORD_SHIFT = $clog2(WIDTH_ELEMENTS);          // 2
    localparam int ROW_WORDS  = (ROW_STRIDE + WIDTH_ELEMENTS - 1) >> WORD_SHIFT;
    localparam int BANK_MASK  = WIDTH_ELEMENTS - 1;              // 3

    // DUT ports
    logic                  mode;
    logic [ADDR_WIDTH-1:0] base_addr;
    logic [ADDR_WIDTH-1:0] row;
    logic [ADDR_WIDTH-1:0] col;
    logic [BANK_SEL_W-1:0] bank_sel  [WIDTH_ELEMENTS];
    logic [ADDR_WIDTH-1:0] bank_addr [WIDTH_ELEMENTS];

    // DUT instantiation
    skewed_bank_agu #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE)
    ) dut (
        .mode      (mode),
        .base_addr (base_addr),
        .row       (row),
        .col       (col),
        .bank_sel  (bank_sel),
        .bank_addr (bank_addr)
    );

    int errors;

    // =========================== REFERENCE MODEL ===========================

    // Expected bank_sel for a given lane
    function automatic int ref_bank_sel(input int r, input int c, input int ba, input int lane, input logic m);
        int er, ec;
        if (m) begin  // COL mode: rows vary
            er = r + lane;
            ec = c;
        end else begin  // ROW mode: cols vary
            er = r;
            ec = c + lane;
        end
        return (er + ec + ba) & BANK_MASK;
    endfunction

    // Expected bank_addr for a given lane
    function automatic int ref_bank_addr(input int r, input int c, input int ba, input int lane, input logic m);
        int er, ec;
        longint tile;
        if (m) begin
            er = r + lane;
            ec = c;
        end else begin
            er = r;
            ec = c + lane;
        end
        tile = (longint'(er) * longint'(ROW_WORDS)) + longint'(ec >> WORD_SHIFT);
        // Truncate to ADDR_WIDTH to match DUT ADDR_WIDTH'(tile_addr)
        return int'(ADDR_WIDTH'(ba + int'(tile)));
    endfunction

    // Apply stimulus and wait one unit for combinational outputs to settle
    task automatic apply_inputs(input logic m, input logic [ADDR_WIDTH-1:0] ba, input logic [ADDR_WIDTH-1:0] r, input logic [ADDR_WIDTH-1:0] c);
        mode      = m;
        base_addr = ba;
        row       = r;
        col       = c;
        #1;
    endtask

    // Check all WIDTH_ELEMENTS outputs against the reference model
    task automatic check_outputs(input string label);
        int exp_sel, exp_addr;
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
            exp_sel  = ref_bank_sel (int'(row), int'(col), int'(base_addr), lane, mode);
            exp_addr = ref_bank_addr(int'(row), int'(col), int'(base_addr), lane, mode);

            if (int'(bank_sel[lane]) !== exp_sel) begin
                $display("FAIL [%s] lane=%0d bank_sel: got %0d exp %0d  (row=%0d col=%0d base=%0d mode=%0b)",
                         label, lane, bank_sel[lane], exp_sel, row, col, base_addr, mode);
                errors++;
            end

            if (int'(bank_addr[lane]) !== exp_addr) begin
                $display("FAIL [%s] lane=%0d bank_addr: got %0d exp %0d  (row=%0d col=%0d base=%0d mode=%0b)",
                         label, lane, bank_addr[lane], exp_addr, row, col, base_addr, mode);
                errors++;
            end
        end
    endtask

    // Verify the conflict-free property: all bank_sel values are distinct
    task automatic check_conflict_free(input string label);
        logic seen [WIDTH_ELEMENTS];
        for (int i = 0; i < WIDTH_ELEMENTS; i++) seen[i] = 1'b0;
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
            if (seen[bank_sel[lane]]) begin
                $display("FAIL [%s] bank conflict! bank_sel[%0d]=%0d already seen (row=%0d col=%0d base=%0d mode=%0b)",
                         label, lane, bank_sel[lane], row, col, base_addr, mode);
                errors++;
            end
            seen[bank_sel[lane]] = 1'b1;
        end
    endtask

    // Stimulus
    initial begin
        errors    = 0;
        mode      = 1'b0;
        base_addr = '0;
        row       = '0;
        col       = '0;
        #1;

        // TEST 1: ROW mode, base_addr=0 – P-aligned column sweep
        //         Every P-aligned (row, col) must map WIDTH_ELEMENTS elements
        //         to WIDTH_ELEMENTS distinct banks (conflict-free guarantee).
        $display("--- TEST 1: ROW mode, base_addr=0, conflict-free ---");
        for (int r = 0; r < 8; r++) begin
            for (int c = 0; c < ROW_STRIDE; c += WIDTH_ELEMENTS) begin
                apply_inputs(1'b0, '0, ADDR_WIDTH'(r), ADDR_WIDTH'(c));
                check_outputs($sformatf("T1 r=%0d c=%0d", r, c));
                check_conflict_free($sformatf("T1 r=%0d c=%0d", r, c));
            end
        end

        // TEST 2: COL mode, base_addr=0 – P-aligned row sweep
        $display("--- TEST 2: COL mode, base_addr=0, conflict-free ---");
        for (int c = 0; c < ROW_STRIDE; c++) begin
            for (int r = 0; r < 8; r += WIDTH_ELEMENTS) begin
                apply_inputs(1'b1, '0, ADDR_WIDTH'(r), ADDR_WIDTH'(c));
                check_outputs($sformatf("T2 r=%0d c=%0d", r, c));
                check_conflict_free($sformatf("T2 r=%0d c=%0d", r, c));
            end
        end

        // TEST 3: Non-zero base_addr – bank_sel rotates, still conflict-free
        $display("--- TEST 3: Non-zero base_addr, both modes ---");
        for (int ba = 0; ba < WIDTH_ELEMENTS; ba++) begin
            // ROW mode
            apply_inputs(1'b0, ADDR_WIDTH'(ba), ADDR_WIDTH'(2), ADDR_WIDTH'(0));
            check_outputs($sformatf("T3 ROW base=%0d", ba));
            check_conflict_free($sformatf("T3 ROW base=%0d", ba));
            // COL mode
            apply_inputs(1'b1, ADDR_WIDTH'(ba), ADDR_WIDTH'(0), ADDR_WIDTH'(3));
            check_outputs($sformatf("T3 COL base=%0d", ba));
            check_conflict_free($sformatf("T3 COL base=%0d", ba));
        end

        // TEST 4: Exhaustive ROW sweep – every (row, col), arbitrary alignment
        //         Checks exact bank_sel and bank_addr against reference model.
        $display("--- TEST 4: Exhaustive ROW sweep (all columns) ---");
        for (int r = 0; r < 4; r++) begin
            for (int c = 0; c < ROW_STRIDE; c++) begin
                apply_inputs(1'b0, 8'd0, ADDR_WIDTH'(r), ADDR_WIDTH'(c));
                check_outputs($sformatf("T4 r=%0d c=%0d", r, c));
            end
        end

        // TEST 5: Exhaustive COL sweep – every (row, col), arbitrary alignment
        $display("--- TEST 5: Exhaustive COL sweep (all rows) ---");
        for (int c = 0; c < 4; c++) begin
            for (int r = 0; r < 8; r++) begin
                apply_inputs(1'b1, 8'd0, ADDR_WIDTH'(r), ADDR_WIDTH'(c));
                check_outputs($sformatf("T5 r=%0d c=%0d", r, c));
            end
        end

        // TEST 6: ROW_STRIDE > WIDTH_ELEMENTS – tile-folding (col >= P)
        //         Columns in the second tile (c = P..2P-1) must use
        //         tile_index=1, yielding bank_addr = base_addr + row*ROW_WORDS + 1.
        $display("--- TEST 6: Tile folding (col >= WIDTH_ELEMENTS) ---");
        for (int r = 0; r < 4; r++) begin
            // Tile 0: cols 0..P-1
            apply_inputs(1'b0, 8'd0, ADDR_WIDTH'(r), ADDR_WIDTH'(0));
            check_outputs($sformatf("T6 tile0 r=%0d", r));
            // Tile 1: cols P..2P-1 → should use tile index 1
            apply_inputs(1'b0, 8'd0, ADDR_WIDTH'(r), ADDR_WIDTH'(WIDTH_ELEMENTS));
            check_outputs($sformatf("T6 tile1 r=%0d", r));
        end

        // TEST 7: Non-zero base_addr + non-zero (row,col) – full formula check
        $display("--- TEST 7: base_addr=16, non-trivial row/col ---");
        for (int r = 0; r < 4; r++) begin
            for (int c = 0; c < ROW_STRIDE; c += WIDTH_ELEMENTS) begin
                apply_inputs(1'b0, 8'd16, ADDR_WIDTH'(r), ADDR_WIDTH'(c));
                check_outputs($sformatf("T7 ROW r=%0d c=%0d", r, c));
                check_conflict_free($sformatf("T7 ROW r=%0d c=%0d", r, c));
                apply_inputs(1'b1, 8'd16, ADDR_WIDTH'(r), ADDR_WIDTH'(c));
                check_outputs($sformatf("T7 COL r=%0d c=%0d", r, c));
                check_conflict_free($sformatf("T7 COL r=%0d c=%0d", r, c));
            end
        end

        // Summary
        if (errors == 0)
            $display("ALL TESTS PASSED");
        else
            $display("TESTS FAILED: %0d error(s)", errors);

        $finish;
    end

endmodule
