`timescale 1ns/1ps
// Verilog-2001 behavioral model for the fixed minGRU-F3 d32 (H50) export; same as ../isim except WIDTH/HIDDEN/LOG2_WIDTH.
module minrnn_model;
    localparam FEATURES = 54, WIDTH = 32, HIDDEN = 64, WINDOW = 100;
    localparam LOG2_WIDTH = 5;  // LayerNorm divides by WIDTH with an arithmetic shift
    localparam signed [63:0] ONE = 64'sd65536;
    localparam signed [63:0] LN_EPS = 64'sd42950;

    reg signed [31:0] input_rows [0:WINDOW*FEATURES-1];
    reg signed [63:0] scores [0:2];

    reg signed [31:0] embedding [0:WIDTH*FEATURES+WIDTH-1];
    reg signed [31:0] wz [0:2*HIDDEN*WIDTH+2*HIDDEN-1];
    reg signed [31:0] wh [0:2*HIDDEN*WIDTH+2*HIDDEN-1];
    reg signed [31:0] conv [0:2*WIDTH*4+2*WIDTH-1];
    reg signed [31:0] down [0:2*WIDTH*HIDDEN+2*WIDTH-1];
    reg signed [31:0] ln [0:6*WIDTH-1];
    reg signed [31:0] head [0:3*WIDTH+3-1];
    reg signed [31:0] lut [0:1023];

    reg signed [63:0] residual [0:WINDOW*WIDTH-1];
    reg signed [63:0] norm_row [0:WIDTH-1];
    reg signed [63:0] norm_history [0:4*WIDTH-1];
    reg signed [63:0] filtered_row [0:WIDTH-1];
    reg signed [63:0] hidden [0:HIDDEN-1];

    initial begin
        $readmemh("hw_export/weights_embed.mem", embedding);
        $readmemh("hw_export/weights_wz.mem", wz);
        $readmemh("hw_export/weights_wh.mem", wh);
        $readmemh("hw_export/weights_conv.mem", conv);
        $readmemh("hw_export/weights_down.mem", down);
        $readmemh("hw_export/weights_norm.mem", ln);
        $readmemh("hw_export/weights_out.mem", head);
        $readmemh("hw_export/sigmoid_lut.mem", lut);
    end

    function [63:0] isqrt;
        input [63:0] value;
        reg [63:0] remainder, result, bit_value;
        integer bit_index;
        begin
            remainder = value;
            result = 0;
            bit_value = 64'h4000000000000000;
            for (bit_index = 0; bit_index < 32; bit_index = bit_index + 1) begin
                if (remainder >= result + bit_value) begin
                    remainder = remainder - (result + bit_value);
                    result = (result >> 1) + bit_value;
                end else begin
                    result = result >> 1;
                end
                bit_value = bit_value >> 2;
            end
            isqrt = result;
        end
    endfunction

    function signed [63:0] sigmoid;
        input signed [63:0] value;
        reg signed [63:0] idx;
        begin
            idx = (value >>> 10) + 512;
            if (idx < 0)
                idx = 0;
            if (idx > 1023)
                idx = 1023;
            sigmoid = lut[idx];
        end
    endfunction

    task layer_norm;
        input integer row;
        input integer layer;
        integer j;
        reg signed [63:0] total, mean, variance_sum, centered, root, unit_value;
        begin
            total = 0;
            for (j = 0; j < WIDTH; j = j + 1)
                total = total + residual[row*WIDTH+j];
            mean = total >>> LOG2_WIDTH;
            variance_sum = 0;
            for (j = 0; j < WIDTH; j = j + 1) begin
                centered = residual[row*WIDTH+j] - mean;
                variance_sum = variance_sum + centered*centered;
            end
            root = isqrt((variance_sum >>> LOG2_WIDTH) + LN_EPS);
            for (j = 0; j < WIDTH; j = j + 1) begin
                centered = residual[row*WIDTH+j] - mean;
                unit_value = (centered <<< 16) / root;
                norm_row[j] = ((unit_value * ln[layer*WIDTH+j]) >>> 16)
                              + ln[(3+layer)*WIDTH+j];
            end
        end
    endtask

    task infer;
        input integer length;
        output integer prediction;
        integer t, j, k, layer, tap, position;
        reg signed [63:0] acc, acc_h, gate, candidate, u;
        begin
            for (t = 0; t < length; t = t + 1) begin
                for (j = 0; j < WIDTH; j = j + 1) begin
                    acc = 0;
                    for (k = 0; k < FEATURES; k = k + 1)
                        acc = acc + input_rows[t*FEATURES+k]*embedding[j*FEATURES+k];
                    residual[t*WIDTH+j] = (acc >>> 16) + embedding[WIDTH*FEATURES+j];
                end
            end

            for (layer = 0; layer < 2; layer = layer + 1) begin
                for (j = 0; j < HIDDEN; j = j + 1)
                    hidden[j] = 0;
                for (j = 0; j < 4*WIDTH; j = j + 1)
                    norm_history[j] = 0;
                for (t = 0; t < length; t = t + 1) begin
                    layer_norm(t, layer);
                    for (j = 0; j < WIDTH; j = j + 1) begin
                        norm_history[(t % 4)*WIDTH+j] = norm_row[j];
                        acc = 0;
                        for (tap = 0; tap < 4; tap = tap + 1) begin
                            position = (t + 1 + tap) % 4;
                            acc = acc + norm_history[position*WIDTH+j]*conv[(layer*WIDTH+j)*4+tap];
                        end
                        filtered_row[j] = (acc >>> 16) + conv[2*WIDTH*4+layer*WIDTH+j];
                    end
                    for (j = 0; j < HIDDEN; j = j + 1) begin
                        acc = 0;
                        acc_h = 0;
                        for (k = 0; k < WIDTH; k = k + 1) begin
                            position = (layer*HIDDEN+j)*WIDTH+k;
                            acc = acc + filtered_row[k]*wz[position];
                            acc_h = acc_h + filtered_row[k]*wh[position];
                        end
                        position = 2*HIDDEN*WIDTH+layer*HIDDEN+j;
                        gate = sigmoid((acc >>> 16) + wz[position]);
                        u = (acc_h >>> 16) + wh[position];
                        if (u < 0)
                            candidate = sigmoid(u);
                        else
                            candidate = u + (ONE >>> 1);
                        hidden[j] = (((ONE-gate)*hidden[j] + gate*candidate) >>> 16);
                    end
                    for (j = 0; j < WIDTH; j = j + 1) begin
                        acc = 0;
                        for (k = 0; k < HIDDEN; k = k + 1)
                            acc = acc + hidden[k]*down[(layer*WIDTH+j)*HIDDEN+k];
                        residual[t*WIDTH+j] = residual[t*WIDTH+j] + (acc >>> 16)
                                              + down[2*WIDTH*HIDDEN+layer*WIDTH+j];
                    end
                end
            end

            layer_norm(length-1, 2);
            prediction = 0;
            for (j = 0; j < 3; j = j + 1) begin
                acc = 0;
                for (k = 0; k < WIDTH; k = k + 1)
                    acc = acc + norm_row[k]*head[j*WIDTH+k];
                scores[j] = (acc >>> 16) + head[3*WIDTH+j];
                if (scores[j] > scores[prediction])
                    prediction = j;
            end
        end
    endtask
endmodule
