// ============================================================================
// Bit-Slice Encoder (per element)
// ============================================================================
// Compresses a single INT8 value into bit-sliced format.
//
// If the 4 MSBs are all identical (MCB=0):
//   encoded_data = 4 LSBs (4 valid bits)
//
// If the 4 MSBs differ (MCB=1):
//   encoded_data = {4 MSBs, 4 LSBs} (8 valid bits)
//
// Output: [sign_bit, MCB, encoded_data[7:0], encoded_len]
// ============================================================================

module bit_encoder(
    input  logic signed [7:0]   data_in,

    output logic                sign_bit,       // MSB of original data
    output logic                mcb,            // 1 = MSBs differ, 0 = MSBs redundant
    output logic [7:0]          encoded_data,   // MCB=0: LSBs in [3:0] | MCB=1: {MSBs, LSBs}
    output logic [3:0]          encoded_len     // number of valid bits (4 or 8)
);

    logic [3:0] msbs, lsbs;
    assign msbs = data_in[7:4];
    assign lsbs = data_in[3:0];

    // Sign bit: MSB of original data
    assign sign_bit = data_in[7];

    // MCB: are all 4 MSBs identical? (all 0000 or all 1111)
    assign mcb = ~(&msbs | &(~msbs));

    // Encoded data: MUX selects based on MCB
    //   MCB=1: concat(MSBs, LSBs) → 8 bits valid
    //   MCB=0: LSBs only          → 4 bits valid (upper 4 bits are zero-padded)
    assign encoded_data = mcb ? {msbs, lsbs} : {4'b0, lsbs};
    assign encoded_len  = mcb ? 4'd8 : 4'd4;

endmodule