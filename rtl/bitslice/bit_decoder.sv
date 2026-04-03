// ============================================================================
// Bit-Slice Decoder (per element)
// ============================================================================
// Reconstructs a full INT8 value from bit-sliced format.
//
// MCB=0: encoded_data[3:0] = LSBs, MSBs reconstructed from sign bit
//   data_out = {sign, sign, sign, sign, encoded_data[3:0]}
//
// MCB=1: encoded_data = {MSBs, LSBs}
//   data_out = encoded_data[7:0]
// ============================================================================

module bit_decoder(
    input  logic        sign_bit,
    input  logic        mcb,
    input  logic [7:0]  encoded_data,

    // Reconstructed full INT8
    output logic signed [7:0] data_out
);

    always_comb begin
        if (mcb) begin
            // MSBs differ: encoded = {MSBs, LSBs}
            data_out  = encoded_data;
        end else begin
            // MSBs redundant: encoded = {0000, LSBs}, reconstruct from sign
            data_out  = {{4{sign_bit}}, encoded_data[3:0]};
        end
    end

endmodule
