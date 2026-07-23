// ============================================================================
// Sample CPU Core Design — VeriSight Test Fixture
// A simplified 5-stage pipelined CPU core with intentional bugs for
// demonstrating VeriSight's triage capabilities.
// ============================================================================

// ── ALU Module ──────────────────────────────────────────────────────────────
module alu (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [31:0] operand_a,
    input  wire [31:0] operand_b,
    input  wire [3:0]  alu_ctrl,
    output reg  [31:0] result,
    output reg         zero_flag,
    output reg         carry_out,
    output reg         overflow
);

    always @(posedge clk) begin
        // BUG: Missing reset — result is not initialized on reset
        // This causes X-propagation when rst_n is deasserted
        case (alu_ctrl)
            4'b0000: result <= operand_a + operand_b;    // ADD
            4'b0001: result <= operand_a - operand_b;    // SUB
            4'b0010: result <= operand_a & operand_b;    // AND
            4'b0011: result <= operand_a | operand_b;    // OR
            4'b0100: result <= operand_a ^ operand_b;    // XOR
            4'b0101: result <= operand_a << operand_b[4:0]; // SLL
            4'b0110: result <= operand_a >> operand_b[4:0]; // SRL
            4'b0111: result <= $signed(operand_a) >>> operand_b[4:0]; // SRA
            4'b1000: result <= (operand_a < operand_b) ? 32'd1 : 32'd0; // SLT
            default: result <= 32'b0;
        endcase

        zero_flag <= (result == 32'b0);
        carry_out <= {1'b0, operand_a} + {1'b0, operand_b} > 33'hFFFFFFFF;
        overflow  <= (operand_a[31] == operand_b[31]) && (result[31] != operand_a[31]);
    end

    // SVA: ALU output valid assertion
    // assert property (@(posedge clk) disable iff (!rst_n)
    //     !$isunknown(result)) else $error("ALU result is X");

endmodule


// ── Pipeline Register Stage ─────────────────────────────────────────────────
module pipeline_reg (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        flush,
    input  wire        stall,
    input  wire [31:0] data_in,
    input  wire        valid_in,
    output reg  [31:0] data_out,
    output reg         valid_out
);

    // BUG: stage2_reg not reset — causes X on output after reset
    reg [31:0] stage1_reg;
    reg [31:0] stage2_reg;  // ← FAULT ORIGIN: no reset initialization

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            stage1_reg <= 32'b0;
            // BUG: stage2_reg is NOT reset here
            valid_out  <= 1'b0;
            data_out   <= 32'b0;
        end else if (flush) begin
            stage1_reg <= 32'b0;
            stage2_reg <= 32'b0;
            valid_out  <= 1'b0;
        end else if (!stall) begin
            stage1_reg <= data_in;
            stage2_reg <= stage1_reg;
            data_out   <= stage2_reg;
            valid_out  <= valid_in;
        end
    end

endmodule


// ── Decoder Module ──────────────────────────────────────────────────────────
module decode (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [31:0] instruction,
    output reg  [3:0]  opcode,
    output reg  [4:0]  rs1,
    output reg  [4:0]  rs2,
    output reg  [4:0]  rd,
    output reg  [31:0] immediate,
    output reg         valid
);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            opcode    <= 4'b0;
            rs1       <= 5'b0;
            rs2       <= 5'b0;
            rd        <= 5'b0;
            immediate <= 32'b0;
            valid     <= 1'b0;
        end else begin
            opcode    <= instruction[31:28];
            rs1       <= instruction[27:23];
            rs2       <= instruction[22:18];
            rd        <= instruction[17:13];
            immediate <= {{20{instruction[12]}}, instruction[12:1]};
            valid     <= 1'b1;
        end
    end

endmodule


// ── Register File ───────────────────────────────────────────────────────────
module regfile (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [4:0]  read_addr1,
    input  wire [4:0]  read_addr2,
    input  wire [4:0]  write_addr,
    input  wire [31:0] write_data,
    input  wire        write_en,
    output wire [31:0] read_data1,
    output wire [31:0] read_data2
);

    reg [31:0] registers [0:31];
    integer i;

    assign read_data1 = (read_addr1 == 5'b0) ? 32'b0 : registers[read_addr1];
    assign read_data2 = (read_addr2 == 5'b0) ? 32'b0 : registers[read_addr2];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < 32; i = i + 1)
                registers[i] <= 32'b0;
        end else if (write_en && write_addr != 5'b0) begin
            registers[write_addr] <= write_data;
        end
    end

endmodule


// ── Hazard Detection Unit ───────────────────────────────────────────────────
module hazard_unit (
    input  wire [4:0]  rs1_decode,
    input  wire [4:0]  rs2_decode,
    input  wire [4:0]  rd_execute,
    input  wire [4:0]  rd_memory,
    input  wire        mem_read_execute,
    input  wire        reg_write_execute,
    input  wire        reg_write_memory,
    output reg  [1:0]  forward_sel_a,
    output reg  [1:0]  forward_sel_b,
    output reg         stall,
    output reg         flush
);

    // Forwarding logic
    always @(*) begin
        forward_sel_a = 2'b00;
        forward_sel_b = 2'b00;
        stall = 1'b0;
        flush = 1'b0;

        // EX hazard forwarding
        if (reg_write_execute && rd_execute != 5'b0 && rd_execute == rs1_decode)
            forward_sel_a = 2'b10;
        if (reg_write_execute && rd_execute != 5'b0 && rd_execute == rs2_decode)
            forward_sel_b = 2'b10;

        // MEM hazard forwarding
        if (reg_write_memory && rd_memory != 5'b0 && rd_memory == rs1_decode)
            forward_sel_a = 2'b01;
        if (reg_write_memory && rd_memory != 5'b0 && rd_memory == rs2_decode)
            forward_sel_b = 2'b01;

        // Load-use hazard → stall
        if (mem_read_execute && (rd_execute == rs1_decode || rd_execute == rs2_decode))
            stall = 1'b1;
    end

endmodule


// ── Top-Level CPU Core ──────────────────────────────────────────────────────
module cpu_core (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [31:0] instruction,
    input  wire [31:0] mem_data_in,
    output wire [31:0] mem_addr,
    output wire [31:0] mem_data_out,
    output wire        mem_write_en,
    output wire        mem_read_en
);

    // Internal wires
    wire [3:0]  opcode;
    wire [4:0]  rs1, rs2, rd;
    wire [31:0] immediate;
    wire        decode_valid;
    wire [31:0] reg_data1, reg_data2;
    wire [31:0] alu_result;
    wire        alu_zero, alu_carry, alu_overflow;
    wire [1:0]  fwd_sel_a, fwd_sel_b;
    wire        hz_stall, hz_flush;

    // Module instantiations
    decode u_decode (
        .clk(clk), .rst_n(rst_n),
        .instruction(instruction),
        .opcode(opcode), .rs1(rs1), .rs2(rs2), .rd(rd),
        .immediate(immediate), .valid(decode_valid)
    );

    regfile u_regfile (
        .clk(clk), .rst_n(rst_n),
        .read_addr1(rs1), .read_addr2(rs2),
        .write_addr(rd), .write_data(alu_result),
        .write_en(decode_valid),
        .read_data1(reg_data1), .read_data2(reg_data2)
    );

    alu u_alu (
        .clk(clk), .rst_n(rst_n),
        .operand_a(reg_data1), .operand_b(reg_data2),
        .alu_ctrl(opcode),
        .result(alu_result), .zero_flag(alu_zero),
        .carry_out(alu_carry), .overflow(alu_overflow)
    );

    pipeline_reg u_pipeline (
        .clk(clk), .rst_n(rst_n),
        .flush(hz_flush), .stall(hz_stall),
        .data_in(alu_result), .valid_in(decode_valid),
        .data_out(mem_data_out), .valid_out(mem_write_en)
    );

    hazard_unit u_hazard (
        .rs1_decode(rs1), .rs2_decode(rs2),
        .rd_execute(rd), .rd_memory(rd),
        .mem_read_execute(1'b0),
        .reg_write_execute(decode_valid),
        .reg_write_memory(1'b0),
        .forward_sel_a(fwd_sel_a), .forward_sel_b(fwd_sel_b),
        .stall(hz_stall), .flush(hz_flush)
    );

    assign mem_addr    = alu_result;
    assign mem_read_en = (opcode == 4'b1010);  // LOAD opcode

endmodule
