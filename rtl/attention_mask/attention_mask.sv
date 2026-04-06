module attention_mask #(
    parameter int VECTOR_SIZE, // Size of the incoming vector row (e.g., C)
    parameter int DATA_WIDTH,
    parameter logic signed [DATA_WIDTH-1:0] MIN_VAL = 32'h80000000 // Most negative value to zero out probabilities in SoftMax
) (
    input  logic                                clk,
    input  logic                                rst_n,

    // Configuration / Setup
    input  logic                                config_valid,
    input  logic [3:0]                          window_size_M,
    input  logic [3:0]                          shift_size_s,
    output logic                                mask_unit_ready,

    // Execution Grid State
    input  logic                                start_mat,       // Identifies beginning of new matrix
    input  logic                                is_last_row_win, // Provided directly from Master Controller
    input  logic                                is_last_col_win, // Provided directly from Master Controller
    
    // Decoupled Data Passthrough
    input  logic                                row_valid_in,
    input  logic signed [DATA_WIDTH-1:0]        data_in [VECTOR_SIZE],
    
    output logic signed [DATA_WIDTH-1:0]        data_out [VECTOR_SIZE],
    output logic [VECTOR_SIZE-1:0]              gating_mask,     // 1 = Pass/Valid, 0 = Block/Invalid
    output logic                                row_valid_out
);

    // FSM State Encoding
    typedef enum logic [1:0] {
        S_IDLE,
        S_SETUP,
        S_READY
    } state_t;

    state_t state;

    // Registers for configuration
    logic [3:0] M_reg;
    logic [3:0] bp; // boundary point for shifts

    // Setup arrays
    logic [VECTOR_SIZE-1:0] base_row_boundary;
    logic [VECTOR_SIZE-1:0] base_col_boundary;

    // FSM Counters
    logic [7:0] setup_count;
    logic [3:0] setup_r;
    logic [3:0] setup_c;

    // Query tracking counters
    logic [3:0] q_r;
    logic [3:0] q_c;

    // FSM Logic
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            mask_unit_ready <= 1'b0;
            M_reg <= '0;
            bp <= '0;
            setup_count <= '0;
            setup_r <= '0;
            setup_c <= '0;
            base_row_boundary <= '0;
            base_col_boundary <= '0;
        end else begin
            case (state)
                S_IDLE: begin
                    if (config_valid) begin
                        M_reg <= window_size_M;
                        bp <= window_size_M - shift_size_s;
                        setup_count <= '0;
                        setup_r <= '0;
                        setup_c <= '0;
                        mask_unit_ready <= 1'b0;
                        state <= S_SETUP;
                    end
                end

                S_SETUP: begin
                    base_row_boundary[setup_count] <= (setup_r >= bp);
                    base_col_boundary[setup_count] <= (setup_c >= bp);

                    if (setup_count == (M_reg * M_reg) - 1) begin
                        mask_unit_ready <= 1'b1;
                        state <= S_READY;
                    end else begin
                        if (setup_c == M_reg - 1) begin
                            setup_c <= '0;
                            setup_r <= setup_r + 1;
                        end else begin
                            setup_c <= setup_c + 1;
                        end
                        setup_count <= setup_count + 1;
                    end
                end

                S_READY: begin
                    if (config_valid) begin
                        M_reg <= window_size_M;
                        bp <= window_size_M - shift_size_s;
                        setup_count <= '0;
                        setup_r <= '0;
                        setup_c <= '0;
                        mask_unit_ready <= 1'b0;
                        state <= S_SETUP;
                    end
                end
                
                default: state <= S_IDLE;
            endcase
        end
    end

    // Active Query Coordinate Trackers
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_r <= '0;
            q_c <= '0;
        end else begin
            if (start_mat) begin
                q_r <= '0;
                q_c <= '0;
            end else if (row_valid_in && mask_unit_ready) begin
                if (q_c == M_reg - 1) begin
                    q_c <= '0;
                    q_r <= q_r + 1;
                end else begin
                    q_c <= q_c + 1;
                end
            end
        end
    end

    // Combinational Zone Logic
    logic q_rz;
    logic q_cz;
    logic [1:0] q_zone;
    logic [VECTOR_SIZE-1:0] next_gating_mask;

    // Temporary arrays for per-index calculations
    logic [VECTOR_SIZE-1:0] k_rz_arr;
    logic [VECTOR_SIZE-1:0] k_cz_arr;
    logic [1:0] k_zone_arr [VECTOR_SIZE];

    always_comb begin
        q_rz = is_last_row_win && (q_r >= bp);
        q_cz = is_last_col_win && (q_c >= bp);
        q_zone = {q_rz, q_cz};
        
        for (int i = 0; i < VECTOR_SIZE; i++) begin
            if (i < M_reg * M_reg) begin
                // Local Key Zones derived directly from base boundaries + global position
                k_rz_arr[i] = is_last_row_win && base_row_boundary[i];
                k_cz_arr[i] = is_last_col_win && base_col_boundary[i];
                k_zone_arr[i] = {k_rz_arr[i], k_cz_arr[i]};
                next_gating_mask[i] = (q_zone == k_zone_arr[i]);
            end else begin
                next_gating_mask[i] = 1'b0;
            end
        end
    end

    // Pipelined Output 
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            row_valid_out <= 1'b0;
            gating_mask <= '0;
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                data_out[i] <= '0;
            end
        end else begin
            // We pipeline the outputs so that downstream Softmax receives 
            // valid gating values and data securely synchronized
            if (mask_unit_ready) begin
                row_valid_out <= row_valid_in;
                if (row_valid_in) begin
                    gating_mask <= next_gating_mask;
                    
                    // Pass data payload safely through the 1-cycle pipeline.
                    // If the mask bit is 0, we forcibly set it to MIN_VAL (e.g. -infinity)
                    // so the subsequent Shift/SoftMax treats it as completely negligible.
                    for (int i = 0; i < VECTOR_SIZE; i++) begin
                        if (next_gating_mask[i]) begin
                            data_out[i] <= data_in[i];
                        end else begin
                            data_out[i] <= MIN_VAL;
                        end
                    end
                end else begin
                    // Keep previous data/mask if row is not valid, or just drop valid
                    // Leaving unchanged is ok as long as row_valid_out is 0
                end
            end else begin
                row_valid_out <= 1'b0;
            end
        end
    end

endmodule
