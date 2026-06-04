// =============================================================================
// systolic_pe
// =============================================================================
// A single processing element (PE) in the output-stationary systolic array.
//
// Each PE performs:
//   mac_sum = acc_live + sign_extend(a_in) * sign_extend(b_in)
//
// The `a_unsigned` mode in the parent core sign-extends a zero bit into a_in
// before it reaches this PE (see systolic_array_core), so all arithmetic here
// is always signed × signed.
//
// Dual-bank accumulator (ping-pong):
//   Two accumulator banks allow consecutive tiles on the same (row, col) to
//   compute simultaneously: while the SA is computing tile N+1, the PE holds
//   the committed result of tile N in the inactive bank without stalling the
//   drain path.  The `active_bank` register toggles on every tile_last beat.
//
//   acc_bank0 / acc_bank1 are the committed partial sums; acc_live is the
//   running accumulator within the current K-dimension tile.
//
// tile_done output:
//   Pulses for exactly one cycle when tile_last_in AND a_valid_in (the final
//   K beat of the current tile is being processed).  systolic_array_controller
//   monitors pe_done[last_row][last_col] as the tile completion signal.
//
// Data forwarding:
//   a_out / b_out propagate a_in / b_in to the adjacent PE without modification,
//   sustaining the wavefront across the full ROW×COL grid.
//
// Upstream: systolic_array_grid (boundary assignments)
// Downstream: systolic_array_grid (a_bus, b_bus; drain mux in systolic_array_driver)
// =============================================================================
module systolic_pe #(
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH
) (
    input  logic                         clk,
    input  logic                         clear_acc,

    // Input operands and valid signals
    input  logic signed [DATA_WIDTH:0]   a_in,
    input  logic signed [DATA_WIDTH-1:0] b_in,
    input  logic                         a_valid_in,
    input  logic                         b_valid_in,
    input  logic                         tile_last_in,

    // Forwarded outputs (for systolic dataflow)
    output logic signed [DATA_WIDTH:0]   a_out,
    output logic signed [DATA_WIDTH-1:0] b_out,
    output logic                         a_valid_out,
    output logic                         b_valid_out,
    output logic                         tile_last_out,

    // Banked accumulated MAC results
    output logic signed [ACC_WIDTH-1:0]  acc_bank0,
    output logic signed [ACC_WIDTH-1:0]  acc_bank1,
    output logic                         tile_done
);

    logic                           active_bank;
    logic                           local_valid;
    logic                           local_last;
    logic                           bank0_we;
    logic                           bank1_we;
    logic signed [DATA_WIDTH:0]     b_mac;
    (* use_dsp = "yes" *) logic signed [2*DATA_WIDTH+1:0] product;
    logic signed [ACC_WIDTH-1:0]    mac_addend;
    logic signed [ACC_WIDTH-1:0]    acc_live;
    (* use_dsp = "yes" *) logic signed [ACC_WIDTH-1:0] mac_sum;

    // local_valid: both operands present this cycle - gates accumulation.
    // local_last:  a_valid AND tile_last - commits the running accumulator.
    // bank*_we:    writes the committed sum into the correct inactive bank.
    assign local_valid = a_valid_in && b_valid_in;
    assign local_last  = a_valid_in && tile_last_in;
    assign bank0_we    = local_last && local_valid && !active_bank;
    assign bank1_we    = local_last && local_valid &&  active_bank;

    // b is zero-extended by one bit so the signed multiply matches the
    // (DATA_WIDTH+1)-wide a_in (which carries a sign-extension guard bit).
    assign b_mac     = $signed({b_in[DATA_WIDTH-1], b_in});
    assign product   = a_in * b_mac;
    assign mac_addend = ACC_WIDTH'(product);
    assign mac_sum   = acc_live + mac_addend;
    // tile_done pulses only when clear_acc is deasserted - suppresses spurious
    // done pulses during the accumulator flush that precedes each new matrix.
    assign tile_done = !clear_acc && local_last && local_valid;

    always_ff @(posedge clk) begin
        if (clear_acc) begin
            a_out       <= '0;
            b_out       <= '0;
            a_valid_out <= 1'b0;
            b_valid_out <= 1'b0;
            tile_last_out <= 1'b0;
            acc_live     <= '0;
            acc_bank0   <= '0;
            acc_bank1   <= '0;
            active_bank <= 1'b0;
        end else begin
            a_out         <= a_in;
            b_out         <= b_in;
            a_valid_out   <= a_valid_in;
            b_valid_out   <= b_valid_in;
            tile_last_out <= tile_last_in;

            if (a_valid_in) begin
                if (local_last) begin
                    if (bank0_we)
                        acc_bank0 <= mac_sum;
                    if (bank1_we)
                        acc_bank1 <= mac_sum;

                    acc_live    <= '0;
                    // toggle active bank on every tile_last beat so the next tile accumulates into the other bank while the current tile's result is held stable for draining.
                    active_bank <= ~active_bank;
                end else if (local_valid) begin
                    acc_live <= mac_sum;
                end
            end
        end
    end

endmodule
