`timescale 1ns / 1ps

module tb_softmax;

    localparam int VECTOR_DIM = 49;
    localparam int DATA_WIDTH = 8;
    localparam int EXP_ADDR_WIDTH = 3;
    localparam int SIGMA_ADDR1_WIDTH = 4;
    localparam int SIGMA_ADDR2_WIDTH = 6;
    localparam int SUM_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM) + 1;

    localparam string EXP_ROM_FILE = "./rtl/softmax/lut_based/exp_lut.mem";
    localparam string SIGMA_ROM_FILE = "./rtl/softmax/lut_based/sigma_lut.mem";
    localparam string DATA_FILE = "./tests/softmax/lut_based/data.mem";

    localparam int PACKED_VEC_WIDTH = VECTOR_DIM * DATA_WIDTH;
    localparam int MASK_PACKED_WIDTH = VECTOR_DIM;

    logic signed [DATA_WIDTH-1:0] in_data [VECTOR_DIM-1:0];
    logic                         mask [VECTOR_DIM-1:0];
    logic [DATA_WIDTH-1:0]        out_data [VECTOR_DIM-1:0];
    logic [DATA_WIDTH-1:0]        expected_out [VECTOR_DIM-1:0];

    logic [PACKED_VEC_WIDTH-1:0] in_pack;
    logic [PACKED_VEC_WIDTH-1:0] out_pack;
    logic [MASK_PACKED_WIDTH-1:0] mask_pack;

    int fd;
    int rc;
    int total_cases;
    int errors;

    softmax_top #(
        .VECTOR_DIM(VECTOR_DIM),
        .DATA_WIDTH(DATA_WIDTH),
        .EXP_ADDR_WIDTH(EXP_ADDR_WIDTH),
        .SIGMA_ADDR1_WIDTH(SIGMA_ADDR1_WIDTH),
        .SIGMA_ADDR2_WIDTH(SIGMA_ADDR2_WIDTH),
        .SUM_WIDTH(SUM_WIDTH),
        .EXP_ROM_FILE(EXP_ROM_FILE),
        .SIGMA_ROM_FILE(SIGMA_ROM_FILE)
    ) dut (
        .in_data(in_data),
        .mask(mask),
        .out_data(out_data)
    );

    task automatic unpack_case_vectors;
        for (int i = 0; i < VECTOR_DIM; i++) begin
            in_data[i] = $signed(in_pack[i*DATA_WIDTH +: DATA_WIDTH]);
            mask[i] = mask_pack[i];
            expected_out[i] = out_pack[i*DATA_WIDTH +: DATA_WIDTH];
        end
    endtask

    task automatic check_case(input int case_idx);
        for (int i = 0; i < VECTOR_DIM; i++) begin
            if (out_data[i] !== expected_out[i]) begin
                $error("Mismatch case=%0d lane=%0d mask=%0b in=%0d out=%0h exp=%0h",
                       case_idx, i, mask[i], in_data[i], out_data[i], expected_out[i]);
                errors++;
            end
        end
    endtask

    initial begin
        in_data = '{default:'0};
        mask = '{default:1'b1};
        expected_out = '{default:'0};
        errors = 0;
        total_cases = 0;

        fd = $fopen(DATA_FILE, "r");
        if (fd == 0) begin
            $fatal(1, "Failed to open data file: %s", DATA_FILE);
        end

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h %h %h\n", in_pack, mask_pack, out_pack);
            if (rc != 3) begin
                string discard_line;
                void'($fgets(discard_line, fd));
                continue;
            end

            total_cases++;
            unpack_case_vectors();

            #1;
            check_case(total_cases);
        end

        $fclose(fd);

        if (total_cases == 0) begin
            $fatal(1, "No valid test vectors found in %s", DATA_FILE);
        end

        if (errors == 0) begin
            $display("All %0d softmax_top combinational vectors passed.", total_cases);
        end else begin
            $fatal(1, "softmax_top failed with %0d mismatches across %0d vectors.", errors, total_cases);
        end

        $finish;
    end

endmodule
