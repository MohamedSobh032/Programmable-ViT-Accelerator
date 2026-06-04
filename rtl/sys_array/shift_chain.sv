// =============================================================================
// shift_chain
// =============================================================================
// Variable-depth registered delay line used to implement the per-row/per-
// column input skew required by the systolic array.
//
// For a systolic array PE at position (row r, col c), its A input must be
// delayed by r cycles and its B input by c cycles so that data arrives at
// exactly the right tile beat.  triangular_buffer instantiates one shift_chain
// per lane, with CHAIN_LEN set to the lane index (0..DIM-1).
//
// CHAIN_LEN == 0 generates a pure wire (zero-cycle passthrough) so the first
// row/column always enters the array without buffering.
//
// The `clear` signal zeroes the shift_valid pipeline to drain stale validity
// markers between tiles.  Data registers are left dirty on clear because the
// associated valid mask suppresses their use.
//
// Upstream: triangular_buffer
// Downstream: systolic_array_core (feeds a_skew_out / b_skew_out)
// =============================================================================
module shift_chain #(
    parameter int DATA_WIDTH,
    parameter int CHAIN_LEN
) (
    input logic                          clk,
    input logic                          rst_n,
    input logic                          clear,

    input logic signed [DATA_WIDTH-1:0]  data_in,
    input logic                          valid_in,

    output logic signed [DATA_WIDTH-1:0] data_out,
    output logic                         valid_out
);

// fifo design
generate
    if (CHAIN_LEN == 0) begin : passthrough
        // Lane 0 always enters the PE grid immediately - no delay needed.
        assign data_out  = data_in;
        assign valid_out = valid_in;

    end else begin : shift_chain
        // shreg_extract = "no" prevents Vivado/Synplify from collapsing these
        // registers into a single SRL primitive, which would share flip-flops
        // across lanes and defeat the per-lane reset requirement.
        (* shreg_extract = "no" *) logic signed [DATA_WIDTH-1:0] shift_data [CHAIN_LEN-1:0];
        (* shreg_extract = "no" *) logic                         shift_valid[CHAIN_LEN-1:0];

        always_ff @(posedge clk) begin
            integer i;
            if (!rst_n) begin
                for (i = 0; i < CHAIN_LEN; i++) begin
                    shift_data[i]  <= '0;
                    shift_valid[i] <= 1'b0;
                end
            end else if (clear) begin
                for (i = 0; i < CHAIN_LEN; i++) begin
                    shift_valid[i] <= 1'b0;
                end
            end else begin
                shift_data[0]  <= data_in;
                shift_valid[0] <= valid_in;
                for (i = 1; i < CHAIN_LEN; i++) begin
                    shift_data[i]  <= shift_data[i-1];
                    shift_valid[i] <= shift_valid[i-1];
                end
            end
        end

        assign data_out  = shift_data[CHAIN_LEN-1];
        assign valid_out = shift_valid[CHAIN_LEN-1];
    end
endgenerate

endmodule
