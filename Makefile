# -----------------------------------------------------------------------------
# Verilator + Accellera UVM 2020-3.2 flow for the Micro-CNN verification env.
# Run every command from this directory (the project root).
# -----------------------------------------------------------------------------

VERILATOR ?= verilator
UVM_HOME ?= $(HOME)/tools/uvm-2020.3.2/1800.2-2020.3.2/src
OBJ_DIR ?= obj_dir
SIM := $(OBJ_DIR)/Vtb_top

TEST      ?= mc_mnist_test
SEED      ?= 1
NUM_ITEMS ?= 5
IMG_IDX   ?= 0
VERB      ?= UVM_MEDIUM
WAVES     ?= 0
SAT_FILE  ?= mem/sat_images.mem

RTL_SRCS := rtl/processing_element.v rtl/systolic_array.v rtl/micro_cnn.v
TB_SRCS  := tb/mc_if.sv tb/mc_pkg.sv tb/tb_top.sv
TB_DEPS  := $(wildcard tb/*.sv) $(wildcard tb/*.svh)
UVM_PKG  := $(UVM_HOME)/uvm_pkg.sv
UVM_DEPS := $(UVM_PKG) $(wildcard $(UVM_HOME)/*.svh)

# UVM_NO_DPI is the supported lightweight configuration used by the
# Verilator/UVM reference example. UVM's optional DPI-backed features (such as
# regex/name checks) are therefore not enabled; the testbench itself uses no DPI.
VFLAGS := --binary --timing --assert --coverage --trace-fst \
          -j 2 -Wno-fatal --top-module tb_top --Mdir $(OBJ_DIR) \
          --timescale 1ns/1ps \
          +define+UVM_NO_DPI \
          +incdir+tb +incdir+$(UVM_HOME)

SIM_ARGS := +UVM_TESTNAME=$(TEST) \
            +UVM_VERBOSITY=$(VERB) \
            +UVM_NO_RELNOTES \
            +NUM_ITEMS=$(NUM_ITEMS) \
            +IMG_IDX=$(IMG_IDX) \
            +SAT_FILE=$(SAT_FILE) \
            +verilator+seed+$(SEED)

ifeq ($(WAVES),1)
SIM_ARGS += +WAVES
endif

.PHONY: all compile run check_mem waves cov regress clean help

all: run

help:
	@echo 'Targets:'
	@echo '  make compile                         Compile the RTL + UVM testbench'
	@echo '  make run                             Run TEST (default: mc_mnist_test)'
	@echo '  make run TEST=mc_single_test IMG_IDX=7'
	@echo '  make run TEST=mc_random_test NUM_ITEMS=3 SEED=42'
	@echo '  make run TEST=mc_sat_test             Requires mem/sat_images.mem'
	@echo '  make run TEST=mc_reset_test'
	@echo '  make waves TEST=mc_single_test        Run and write micro_cnn.fst'
	@echo '  make cov                              Summarize coverage.dat'
	@echo '  make regress                          Run all named tests'
	@echo '  make clean                            Remove generated build/sim files'

check_mem:
	@missing=0; \
	for f in conv1_w.mem conv1_b.mem conv2_w.mem conv2_b.mem fc_w.mem fc_b.mem image.mem test_labels.mem ref_logits.mem; do \
	  if [ ! -f "mem/$$f" ]; then echo "MISSING: mem/$$f"; missing=1; fi; \
	done; \
	if [ "$$missing" -ne 0 ]; then \
	  echo 'Copy the original .mem files from your Downloads folder into ./mem/'; exit 1; \
	fi

$(SIM): $(RTL_SRCS) $(TB_SRCS) $(TB_DEPS) $(UVM_DEPS) Makefile
	@test -f "$(UVM_PKG)" || { echo "UVM package not found: $(UVM_PKG)"; exit 1; }
	$(VERILATOR) $(VFLAGS) \
		$(UVM_PKG) \
		$(RTL_SRCS) \
		tb/mc_if.sv tb/mc_pkg.sv tb/tb_top.sv

compile: $(SIM)

run: compile check_mem
	./$(SIM) $(SIM_ARGS) | tee $(TEST)_$(SEED).log

waves:
	$(MAKE) run WAVES=1

cov:
	@test -f coverage.dat || { echo 'coverage.dat not found. Run a simulation built with --coverage first.'; exit 1; }
	verilator_coverage --report summary coverage.dat

regress: compile check_mem
	@set -e; \
	for t in mc_mnist_test mc_single_test mc_random_test mc_sparse_test mc_corner_test mc_sat_test mc_reset_test mc_regress_test; do \
	  echo "===== $$t ====="; \
	  $(MAKE) --no-print-directory run TEST=$$t SEED=$(SEED) NUM_ITEMS=$(NUM_ITEMS) VERB=UVM_LOW; \
	done

clean:
	rm -rf $(OBJ_DIR) coverage.dat micro_cnn.fst *.log
