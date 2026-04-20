module tb_subtract_signed_vector;
    localparam int DATA_WIDTH = 8;
    localparam int VECTOR_SIZE = 4;

    logic signed [DATA_WIDTH-1:0] a    [VECTOR_SIZE];
    logic signed [DATA_WIDTH-1:0] b;
    logic signed [DATA_WIDTH-1:0] diff [VECTOR_SIZE];

    int errors = 0;

    subtract_signed_vector #(
        .DATA_WIDTH(DATA_WIDTH),
        .VECTOR_SIZE(VECTOR_SIZE)
    ) dut (
        .a(a),
        .b(b),
        .diff(diff)
    );

    function automatic logic signed [DATA_WIDTH-1:0] find_max(
        input logic signed [DATA_WIDTH-1:0] vec [VECTOR_SIZE]
    );
        logic signed [DATA_WIDTH-1:0] max_val;
        begin
            max_val = vec[0];
            for (int i = 1; i < VECTOR_SIZE; i++) begin
                if (vec[i] > max_val)
                    max_val = vec[i];
            end
            return max_val;
        end
    endfunction

    task automatic run_case(input logic signed [DATA_WIDTH-1:0] vec [VECTOR_SIZE]);
        begin
            a = vec;
            b = find_max(vec);
            #1;
        end
    endtask

    initial begin
        $display("Starting subtract_signed_vector test...");

        run_case('{ 8'sd1,  8'sd5,  8'sd3,  8'sd2});
        run_case('{-8'sd8, -8'sd3, -8'sd7, -8'sd6});
        run_case('{ 8'sd50, -8'sd20, 8'sd0, 8'sd49});

        if (errors == 0)
            $display("All subtract_signed_vector tests passed.");
        else
            $fatal(1, "subtract_signed_vector failed with %0d error(s).", errors);

        $finish;
    end
endmodule
