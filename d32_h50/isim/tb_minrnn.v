`timescale 1ns/1ps
module tb_minrnn;
    localparam FEATURES = 54, WINDOW = 100, DAY_ROWS = 31937;
    integer vectors, golden, status, first_row, count, row, stock, length;
    integer expected_class, prediction, word_index, byte_index, next_byte, checked;
    reg [31:0] word_value;
    reg [1023:0] header;
    reg signed [63:0] expected_up, expected_stationary, expected_down;

    minrnn_model model();

    initial begin
        // Wait for the model's ROM initialization.
        #1;
        if (!$value$plusargs("first=%d", first_row))
            first_row = 97;
        if (!$value$plusargs("count=%d", count))
            count = 4;
        if (first_row < 0 || first_row >= DAY_ROWS || count <= 0 || count > DAY_ROWS-first_row) begin
            $display("FAIL invalid row range");
            $finish;
        end

        vectors = $fopen("hw_export/test_vectors.bin", "rb");
        golden = $fopen("hw_export/golden_outputs.csv", "r");
        if (vectors == 0 || golden == 0) begin
            $display("FAIL cannot open the export; run from the repository root");
            $finish;
        end
        status = $fgets(header, golden);
        checked = 0;
        while (!$feof(golden) && checked < count) begin
            status = $fscanf(golden, "%d,%d,%d,%d,%d,%d,%d\n",
                             row, stock, length, expected_up, expected_stationary,
                             expected_down, expected_class);
            if (status != 7 || length < 1 || length > WINDOW || length > row+1) begin
                $display("FAIL malformed golden row");
                $finish;
            end
            if (row >= first_row) begin
                if (row != first_row + checked) begin
                    $display("FAIL missing or out-of-order golden row");
                    $finish;
                end
                status = $fseek(vectors, (row-length+1)*FEATURES*4, 0);
                if (status != 0) begin
                    $display("FAIL could not seek to row %0d", row);
                    $finish;
                end
                for (word_index = 0; word_index < length*FEATURES; word_index = word_index + 1) begin
                    for (byte_index = 0; byte_index < 4; byte_index = byte_index + 1) begin
                        next_byte = $fgetc(vectors);
                        if (next_byte < 0) begin
                            $display("FAIL truncated test vectors");
                            $finish;
                        end
                        word_value[8*byte_index+:8] = next_byte[7:0];
                    end
                    model.input_rows[word_index] = word_value;
                end
                model.infer(length, prediction);
                if (model.scores[0] !== expected_up ||
                    model.scores[1] !== expected_stationary ||
                    model.scores[2] !== expected_down ||
                    prediction !== expected_class) begin
                    $display("FAIL row %0d actual %0d,%0d,%0d class %0d expected %0d,%0d,%0d class %0d",
                             row, model.scores[0], model.scores[1], model.scores[2], prediction,
                             expected_up, expected_stationary, expected_down, expected_class);
                    $finish;
                end
                checked = checked + 1;
            end
        end
        $fclose(vectors);
        $fclose(golden);
        if (checked == count)
            $display("PASS %0d rows match golden logits and classes", checked);
        else
            $display("FAIL checked %0d of %0d rows", checked, count);
        $finish;
    end
endmodule
