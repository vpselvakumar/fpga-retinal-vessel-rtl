// ============================================================
// metrics_engine.v - streams the result out and evaluates it
//   TP/TN/FP/FN over the official FOV, then (Q0.20 fixed point)
//   Sensitivity, Specificity, Accuracy, Precision, F1 = 2TP/(2TP+FP+FN)
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module metrics_engine #(
    parameter integer N  = 565 * 584,
    parameter integer AW = 19
) (
    input  wire          clk, rst, start,
    output wire [AW-1:0] raddr,            // pred / gt / fov / V
    input  wire          pred_rdata,
    input  wire          gt_rdata,
    input  wire          fov_rdata,
    input  wire [15:0]   v_rdata,
    output reg           out_valid,
    output reg           out_pred,
    output reg  [15:0]   out_v,
    output reg  [19:0]   tp, tn, fp, fn,
    output reg  [20:0]   sens, spec, acc, prec, f1,
    output reg           done
);
    localparam [3:0] S_IDLE = 4'd0, S_RUN = 4'd1, S_LAST = 4'd2,
                     S_D0 = 4'd3, S_D1 = 4'd4, S_D2 = 4'd5, S_D3 = 4'd6, S_D4 = 4'd7,
                     S_DL = 4'd8, S_DW = 4'd10, S_DONE = 4'd9;
    reg [3:0]    st;
    reg [AW-1:0] a;
    reg          dv;
    assign raddr = a;

    reg          dstart;
    reg  [40:0]  dnum;
    reg  [20:0]  dden;
    wire         dbusy, ddone;
    wire [40:0]  dq;
    wire [20:0]  drem;
    div_seq #(.WN(41), .WD(21)) u_div (
        .clk(clk), .rst(rst), .start(dstart), .num(dnum), .den(dden),
        .busy(dbusy), .done(ddone), .quo(dq), .rem(drem));
    reg [2:0] which;
    wire [3:0] nxt_st = (which == 3'd0) ? S_D1 : (which == 3'd1) ? S_D2 :
                        (which == 3'd2) ? S_D3 : (which == 3'd3) ? S_D4 : S_DONE;

    always @(posedge clk) begin
        out_valid <= 1'b0;
        done      <= 1'b0;
        dstart    <= 1'b0;
        if (rst) begin
            st <= S_IDLE; dv <= 1'b0;
        end else begin
            dv <= 1'b0;
            if (dv) begin
                out_valid <= 1'b1;
                out_pred  <= pred_rdata;
                out_v     <= v_rdata;
                if (fov_rdata) begin
                    if ( pred_rdata &&  gt_rdata) tp <= tp + 20'd1;
                    if (!pred_rdata && !gt_rdata) tn <= tn + 20'd1;
                    if ( pred_rdata && !gt_rdata) fp <= fp + 20'd1;
                    if (!pred_rdata &&  gt_rdata) fn <= fn + 20'd1;
                end
            end
            case (st)
            S_IDLE: if (start) begin
                a <= 0; tp <= 0; tn <= 0; fp <= 0; fn <= 0;
                st <= S_RUN;
            end
            S_RUN: begin
                dv <= 1'b1;
                if (a == N - 1) st <= S_LAST;
                else a <= a + 1'b1;
            end
            S_LAST: if (!dv) st <= S_D0;            // counters final
            // ratios: (num << 20) / den   (den == 0 -> 0)
            S_D0: begin which <= 3'd0; dnum <= {1'b0, tp, 20'd0};               dden <= tp + fn;           st <= S_DL; end
            S_D1: begin which <= 3'd1; dnum <= {1'b0, tn, 20'd0};               dden <= tn + fp;           st <= S_DL; end
            S_D2: begin which <= 3'd2; dnum <= {({1'b0, tp} + {1'b0, tn}), 20'd0}; dden <= tp + tn + fp + fn; st <= S_DL; end
            S_D3: begin which <= 3'd3; dnum <= {1'b0, tp, 20'd0};               dden <= tp + fp;           st <= S_DL; end
            S_D4: begin which <= 3'd4; dnum <= {tp, 21'd0};                     dden <= 2 * tp + fp + fn;  st <= S_DL; end
            S_DL: begin
                if (dden == 21'd0) begin
                    case (which)
                        3'd0: sens <= 21'd0; 3'd1: spec <= 21'd0; 3'd2: acc <= 21'd0;
                        3'd3: prec <= 21'd0; default: f1 <= 21'd0;
                    endcase
                    st <= nxt_st;
                end else begin
                    dstart <= 1'b1;
                    st <= S_DW;
                end
            end
            S_DW: if (ddone) begin
                case (which)
                    3'd0: sens <= dq[20:0]; 3'd1: spec <= dq[20:0]; 3'd2: acc <= dq[20:0];
                    3'd3: prec <= dq[20:0]; default: f1 <= dq[20:0];
                endcase
                st <= nxt_st;
            end
            S_DONE: begin done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
