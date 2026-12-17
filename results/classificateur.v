module classificateur
  (input  [31:0] x1,
   input  [31:0] x2,
   input  [31:0] x3,
   input  [31:0] x4,
   input  [31:0] x5,
   output [31:0] z_score,
   output prediction);
  wire [31:0] score_internal;
  wire [31:0] n3;
  wire [31:0] n5;
  wire [31:0] n6;
  wire [31:0] n8;
  wire [31:0] n9;
  wire [31:0] n11;
  wire [31:0] n12;
  wire [31:0] n14;
  wire [31:0] n15;
  wire [31:0] n17;
  wire n20;
  wire n21;
  assign z_score = score_internal; //(module output)
  assign prediction = n21; //(module output)
  /*# vhdl\classificateur.vhd:20:12 */
  assign score_internal = n17; // (signal)
  /*# vhdl\classificateur.vhd:26:12 */
  assign n3 = $signed(x1) * $signed(32'b00000000000000000000100100000011); // smul
  /*# vhdl\classificateur.vhd:27:12 */
  assign n5 = $signed(x2) * $signed(32'b00000000000000000000010101101000); // smul
  /*# vhdl\classificateur.vhd:27:7 */
  assign n6 = n3 + n5;
  /*# vhdl\classificateur.vhd:28:12 */
  assign n8 = $signed(x3) * $signed(32'b00000000000000000000011001110001); // smul
  /*# vhdl\classificateur.vhd:28:7 */
  assign n9 = n6 + n8;
  /*# vhdl\classificateur.vhd:29:12 */
  assign n11 = $signed(x4) * $signed(32'b00000000000000000000000101101011); // smul
  /*# vhdl\classificateur.vhd:29:7 */
  assign n12 = n9 + n11;
  /*# vhdl\classificateur.vhd:30:12 */
  assign n14 = $signed(x5) * $signed(32'b00000000000000000000011101110100); // smul
  /*# vhdl\classificateur.vhd:30:7 */
  assign n15 = n12 + n14;
  /*# vhdl\classificateur.vhd:31:7 */
  assign n17 = n15 - 32'b00000000100101110011101100100100;
  /*# vhdl\classificateur.vhd:36:43 */
  assign n20 = $signed(score_internal) >= $signed(32'b00000000000000000000000000000000);
  /*# vhdl\classificateur.vhd:36:23 */
  assign n21 = n20 ? 1'b1 : 1'b0;
endmodule

