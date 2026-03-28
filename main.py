"""
main.py  --  RISC-V Processor Comparison: Single-Cycle vs Pipelined
===================================================================
This is the main entry point.  It:
  1. Defines a sample RISC-V program and initial memory values
  2. Runs the program on the Single-Cycle processor
  3. Runs the SAME program on the 5-Stage Pipelined processor
  4. Compares the results (cycles, CPI, execution time) in a table

Run with:
    python main.py
"""

from single_cycle import SingleCycleProcessor
from pipelined   import PipelinedProcessor


# --------------------------------------------------------------
#  Sample RISC-V program
# --------------------------------------------------------------
# This small program demonstrates all five supported instructions.
# It loads values from memory, performs arithmetic, stores results
# back, and includes a branch.

SAMPLE_PROGRAM = [
    "lw   x1, 0(x0)",       # x1 = Mem[0]        -> load 10
    "lw   x2, 4(x0)",       # x2 = Mem[4]        -> load 20
    "add  x3, x1, x2",      # x3 = x1 + x2       -> 30
    "sub  x4, x2, x1",      # x4 = x2 - x1       -> 10
    "sw   x3, 8(x0)",       # Mem[8] = x3         -> store 30
    "sw   x4, 12(x0)",      # Mem[12] = x4        -> store 10
    "add  x5, x3, x4",      # x5 = x3 + x4       -> 40
    "sub  x6, x3, x4",      # x6 = x3 - x4       -> 20
    "beq  x4, x1, 8",       # if x4 == x1, skip next  (both are 10 -> TAKEN)
    "add  x7, x0, x0",      # SKIPPED (x7 stays 0)
    "add  x8, x5, x6",      # x8 = x5 + x6       -> 60
]

# Initial data memory:  address -> value
INITIAL_DATA = {
    0: 10,    # Mem[0] = 10
    4: 20,    # Mem[4] = 20
}


# --------------------------------------------------------------
#  Clock assumptions for execution-time calculation
# --------------------------------------------------------------
# Single-cycle needs a slower clock because each cycle must be
# long enough for the slowest instruction (lw: IF+ID+EX+MEM+WB).
# Pipelined can use a faster clock because each stage is shorter.

SINGLE_CYCLE_CLOCK_GHZ = 1.0    # 1 GHz  ->  1 ns per cycle
PIPELINED_CLOCK_GHZ    = 1.5    # 1.5 GHz -> 0.667 ns per cycle


# --------------------------------------------------------------
#  Run both processors
# --------------------------------------------------------------
def main():
    print()
    print("+" + "=" * 78 + "+")
    print("|" + "  RISC-V PROCESSOR SIMULATOR  --  Single-Cycle vs 5-Stage Pipelined".center(78) + "|")
    print("+" + "=" * 78 + "+")
    print()

    # --- Display the program being run ---
    print("  SAMPLE PROGRAM")
    print("  " + "-" * 50)
    for i, instr in enumerate(SAMPLE_PROGRAM):
        print(f"    PC={i*4:<4}  {instr}")
    print("  " + "-" * 50)
    print(f"  Initial Data Memory: {INITIAL_DATA}")
    print()

    # -- 1. Single-Cycle Processor --
    sc = SingleCycleProcessor(SAMPLE_PROGRAM, INITIAL_DATA)
    sc.run()
    sc.print_trace()

    # -- 2. Pipelined Processor --
    pl = PipelinedProcessor(SAMPLE_PROGRAM, INITIAL_DATA)
    pl.run()
    pl.print_trace()

    # -- 3. Verify both processors produced the same results --
    print("=" * 80)
    print("  REGISTER FILE COMPARISON (non-zero registers)")
    print("=" * 80)
    sc_regs = sc.reg_file.dump()
    pl_regs = pl.reg_file.dump()
    print(f"  {'Register':<10} {'Single-Cycle':>14} {'Pipelined':>14}  {'Match':>6}")
    print("  " + "-" * 50)
    all_keys = sorted(set(list(sc_regs.keys()) + list(pl_regs.keys())),
                      key=lambda k: int(k[1:]))
    for reg in all_keys:
        sv = sc_regs.get(reg, 0)
        pv = pl_regs.get(reg, 0)
        match = "YES" if sv == pv else "NO"
        print(f"  {reg:<10} {sv:>14} {pv:>14}  {match:>6}")
    print()

    print("  DATA MEMORY COMPARISON")
    print("  " + "-" * 50)
    sc_data = sc.memory.dump_data()
    pl_data = pl.memory.dump_data()
    all_addrs = sorted(set(list(sc_data.keys()) + list(pl_data.keys())))
    print(f"  {'Address':<10} {'Single-Cycle':>14} {'Pipelined':>14}  {'Match':>6}")
    print("  " + "-" * 50)
    for addr in all_addrs:
        sv = sc_data.get(addr, 0)
        pv = pl_data.get(addr, 0)
        match = "YES" if sv == pv else "NO"
        print(f"  {addr:<10} {sv:>14} {pv:>14}  {match:>6}")
    print()

    # -- 4. Performance Comparison Table --
    sc_cycles = sc.cycle_count
    pl_cycles = pl.cycle_count
    sc_instrs = sc.instruction_count
    pl_instrs = pl.instruction_count
    sc_cpi    = sc.get_cpi()
    pl_cpi    = pl.get_cpi()

    sc_time_ns = sc_cycles / SINGLE_CYCLE_CLOCK_GHZ   # ns
    pl_time_ns = pl_cycles / PIPELINED_CLOCK_GHZ       # ns

    print("=" * 80)
    print("  PERFORMANCE COMPARISON TABLE")
    print("=" * 80)
    print(f"  {'Metric':<35} {'Single-Cycle':>18} {'Pipelined':>18}")
    print("  " + "-" * 74)
    print(f"  {'Instructions Executed':<35} {sc_instrs:>18} {pl_instrs:>18}")
    print(f"  {'Total Clock Cycles':<35} {sc_cycles:>18} {pl_cycles:>18}")
    print(f"  {'CPI (Cycles Per Instruction)':<35} {sc_cpi:>18.2f} {pl_cpi:>18.2f}")
    print(f"  {'Clock Rate':<35} {str(SINGLE_CYCLE_CLOCK_GHZ) + ' GHz':>18} {str(PIPELINED_CLOCK_GHZ) + ' GHz':>18}")
    print(f"  {'Clock Period':<35} {str(round(1/SINGLE_CYCLE_CLOCK_GHZ, 3)) + ' ns':>18} {str(round(1/PIPELINED_CLOCK_GHZ, 3)) + ' ns':>18}")
    print(f"  {'Total Execution Time':<35} {str(round(sc_time_ns, 2)) + ' ns':>18} {str(round(pl_time_ns, 2)) + ' ns':>18}")
    print(f"  {'Stalls (data hazards)':<35} {'N/A':>18} {pl.stall_count:>18}")
    print(f"  {'Flushes (control hazards)':<35} {'N/A':>18} {pl.flush_count:>18}")
    print("  " + "-" * 74)
    speedup = sc_time_ns / pl_time_ns if pl_time_ns > 0 else 0
    print(f"  {'Pipelined Speedup':<35} {str(round(speedup, 2)) + 'x':>18}")
    print()

    # -- 5. Summary --
    print("=" * 80)
    print("  SUMMARY")
    print("=" * 80)
    print(f"""
  * The Single-Cycle processor completed {sc_instrs} instructions in
    {sc_cycles} cycles (CPI = {sc_cpi:.2f}) -- every instruction takes exactly 1 cycle.

  * The Pipelined processor completed {pl_instrs} instructions in
    {pl_cycles} cycles (CPI = {pl_cpi:.2f}) -- extra cycles come from:
      - {pl.stall_count} stall(s) due to load-use data hazards
      - {pl.flush_count} flush(es) due to taken branches (control hazards)

  * Despite the higher CPI, the pipelined processor can run at a faster
    clock rate ({PIPELINED_CLOCK_GHZ} GHz vs {SINGLE_CYCLE_CLOCK_GHZ} GHz), giving it a total
    execution time of {round(pl_time_ns, 2)} ns vs {round(sc_time_ns, 2)} ns.

  * Pipelined Speedup = {round(speedup, 2)}x
""")


if __name__ == "__main__":
    main()
