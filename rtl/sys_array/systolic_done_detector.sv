// =============================================================================
// systolic_done_detector
// =============================================================================
// Fires a single-cycle `done` pulse exactly when the last accumulator result
// has settled after one tile of data has been fed into systolic_array_core.
//
// Latency model (from first feed_valid cycle):
//   skew_a  = ROW - 1        triangular_buffer adds one cycle per row
//   skew_b  = COL - 1        triangular_buffer adds one cycle per col
//   drain   = ROW + COL - 1  time for the last data to ripple to acc[ROW-1][COL-1]
//   -------
//   total   = K + (ROW-1) + (COL-1) + (ROW+COL-1)
//           = K + 2*ROW + 2*COL - 3
//
// `K` is the inner dimension of the current tile (passed in as a runtime port
// so the same module works for non-square tiles at the edge of a large matrix).
// =============================================================================

module systolic_done_detector #(
    parameter int ROW,
    parameter int COL,
    // Width wide enough to hold K + 2*ROW + 2*COL - 3
    parameter int CTR_WIDTH = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,
    // Pulse for one cycle when the first feed_valid arrives for a new tile.
    // The detector arms itself on this edge and starts counting.
    input  logic                    start,
    // Depth of the current tile (inner-product dimension).
    // May be < full K at the last tile.
    input  logic [CTR_WIDTH-1:0]    tile_k,
    // Single-cycle pulse: all acc values are now valid for readout.
    output logic                    done
);

    localparam int FIXED_LAT = 2*ROW + 2*COL - 3; // skew_a + skew_b + drain

    logic                  counting;
    logic [CTR_WIDTH-1:0]  target;
    logic [CTR_WIDTH-1:0]  count;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            counting <= '0;
            target   <= '0;
            count    <= '0;
            done     <= '0;
        end else begin
            done <= '0; // default: not done

            if (start) begin
                // Arm: total wait = tile_k + fixed pipeline latency
                // Subtract 1 because we're already in the first valid cycle.
                target   <= tile_k + CTR_WIDTH'(FIXED_LAT) - 1;
                count    <= '0;
                counting <= '1;
            end else if (counting) begin
                if (count == target) begin
                    done     <= '1;
                    counting <= '0;
                end else begin
                    count <= count + 1;
                end
            end
        end
    end

endmodule
