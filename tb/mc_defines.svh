// -----------------------------------------------------------------------
// mc_defines.svh - shared macros
//
// MEM_DIR is where the .mem files (weights, images, labels, reference
// logits) are found, relative to the simulation directory. Both the DUT's
// $readmemh calls and the testbench's file reader use it.
// Override at compile time with +define+MEM_DIR=\"some/dir/\"
// -----------------------------------------------------------------------
`ifndef MC_DEFINES_SVH
`define MC_DEFINES_SVH

`ifndef MEM_DIR
`define MEM_DIR "mem/"
`endif

`endif
