module softmax_row_scheduler #(
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1)
) (
    input  logic                 row_ready_i [VECTOR_DIM-1:0],
    input  logic                 engine_busy_i,
    output logic                 launch_valid_o,
    output logic [ROW_LEN_W-1:0] launch_row_o
);

    always_comb begin
        launch_valid_o = 1'b0;
        launch_row_o   = '0;
        if (!engine_busy_i) begin
            for (int row = 0; row < VECTOR_DIM; row++) begin
                if (!launch_valid_o && row_ready_i[row]) begin
                    launch_valid_o = 1'b1;
                    launch_row_o   = ROW_LEN_W'(row);
                end
            end
        end
    end

endmodule