"""
pipelined.py  --  5-Stage Pipelined RISC-V Processor Simulator
==============================================================
A pipelined processor overlaps instruction execution across 5 stages:

    IF  (Instruction Fetch)
    ID  (Instruction Decode / Register Read)
    EX  (Execute / ALU operation)
    MEM (Memory Access)
    WB  (Write-Back to register file)

While one instruction is in EX, the next is in ID, and the one after
is in IF -- this improves throughput compared to single-cycle.

However, pipelines introduce HAZARDS:

  * DATA HAZARDS  -- A later instruction needs a value that an earlier
    instruction hasn't written back yet.
    -> Solved with FORWARDING (bypass the value from EX/MEM or MEM/WB
       back to the EX stage input) and STALLING for load-use hazards
       (a `lw` result isn't available until after the MEM stage, so
       we must stall for 1 cycle if the very next instruction needs it).

  * CONTROL HAZARDS -- A branch (`beq`) changes the PC, but we've
    already fetched the next instruction assuming no branch.
    -> Solved by assuming "predict not taken" and FLUSHING the
       incorrectly-fetched instruction if the branch IS taken.
"""

from components import ALU, RegisterFile, Memory, InstructionDecoder


# --------------------------------------------------------------
#  Pipeline Register data containers
# --------------------------------------------------------------
# These act like the latches between pipeline stages.  At the end of
# each cycle the values are copied from one stage to the next.

class IF_ID:
    """Latch between Instruction Fetch and Instruction Decode."""
    def __init__(self):
        self.pc = 0
        self.instruction = None   # raw instruction string
        self.valid = False        # True if this stage holds real work

class ID_EX:
    """Latch between Instruction Decode and Execute."""
    def __init__(self):
        self.pc = 0
        self.opcode = None
        self.rd = None
        self.rs1 = None
        self.rs2 = None
        self.rs1_val = 0
        self.rs2_val = 0
        self.imm = None
        self.instruction = None
        self.valid = False

class EX_MEM:
    """Latch between Execute and Memory Access."""
    def __init__(self):
        self.pc = 0
        self.opcode = None
        self.rd = None
        self.rs2_val = 0          # needed for sw (store word)
        self.alu_result = 0
        self.zero_flag = False
        self.imm = None
        self.instruction = None
        self.valid = False

class MEM_WB:
    """Latch between Memory Access and Write-Back."""
    def __init__(self):
        self.pc = 0
        self.opcode = None
        self.rd = None
        self.alu_result = 0
        self.mem_data = 0
        self.instruction = None
        self.valid = False


# --------------------------------------------------------------
#  Pipelined Processor
# --------------------------------------------------------------
class PipelinedProcessor:
    """Simulates a 5-stage pipelined RISC-V processor."""

    def __init__(self, instructions: list[str], data_memory: dict[int, int] = None):
        self.memory   = Memory(instructions, data_memory)
        self.reg_file = RegisterFile()
        self.alu      = ALU()
        self.decoder  = InstructionDecoder()

        self.pc = 0
        self.cycle_count = 0
        self.instruction_count = 0   # instructions that reach WB
        self.stall_count = 0
        self.flush_count = 0

        # Pipeline registers (current values & next-cycle buffers)
        self.if_id  = IF_ID()
        self.id_ex  = ID_EX()
        self.ex_mem = EX_MEM()
        self.mem_wb = MEM_WB()

        self.finished_fetching = False   # True when PC goes past program
        self.log = []                     # per-cycle pipeline state

    # ----------------------------------------------------------
    #  Hazard Detection
    # ----------------------------------------------------------
    def _detect_load_use_hazard(self) -> bool:
        """
        A LOAD-USE hazard happens when:
          * The instruction in EX is a `lw`, AND
          * The instruction in ID needs the value that `lw` will load.
        In that case we must STALL for 1 cycle (insert a bubble).
        """
        if not self.id_ex.valid or self.id_ex.opcode != "lw":
            return False
        if not self.if_id.valid:
            return False

        # Decode the instruction waiting in IF/ID
        next_decoded = self.decoder.decode(self.if_id.instruction)
        next_rs1 = next_decoded.get("rs1")
        next_rs2 = next_decoded.get("rs2")
        lw_rd = self.id_ex.rd

        # Check if either source register of the next instruction
        # matches the destination of the `lw` in the EX stage
        if lw_rd is not None and lw_rd != 0:
            if next_rs1 == lw_rd or next_rs2 == lw_rd:
                return True
        return False

    def _get_forwarded_value(self, reg, original_val: int) -> int:
        """
        FORWARDING (bypassing): if a previous instruction that is
        still in the pipeline has already computed the value we need,
        grab it directly instead of reading the (stale) register file.

        Priority: EX/MEM result > MEM/WB result > register file value.
        """
        # If the register is None (e.g. unused field), no forwarding needed
        if reg is None:
            return original_val
        # Forward from EX/MEM stage (most recent result)
        if (self.ex_mem.valid
                and self.ex_mem.rd is not None
                and self.ex_mem.rd != 0
                and self.ex_mem.rd == reg
                and self.ex_mem.opcode != "sw"
                and self.ex_mem.opcode != "beq"):
            if self.ex_mem.opcode == "lw":
                # The load data is available only after MEM, but
                # by the time the dependent instruction reaches EX
                # we will have already stalled 1 cycle, so the
                # MEM/WB register will have it (handled below).
                pass
            else:
                return self.ex_mem.alu_result

        # Forward from MEM/WB stage
        if (self.mem_wb.valid
                and self.mem_wb.rd is not None
                and self.mem_wb.rd != 0
                and self.mem_wb.rd == reg
                and self.mem_wb.opcode != "sw"
                and self.mem_wb.opcode != "beq"):
            if self.mem_wb.opcode == "lw":
                return self.mem_wb.mem_data
            else:
                return self.mem_wb.alu_result

        return original_val

    # ----------------------------------------------------------
    #  Individual pipeline stages (run in REVERSE order so that
    #  later stages read the OLD values before earlier stages
    #  overwrite them)
    # ----------------------------------------------------------

    def _stage_WB(self):
        """Write-Back: write the result to the register file."""
        if not self.mem_wb.valid:
            return
        opcode = self.mem_wb.opcode
        rd     = self.mem_wb.rd

        if opcode in ("add", "sub") and rd is not None and rd != 0:
            self.reg_file.write(rd, self.mem_wb.alu_result)
        elif opcode == "lw" and rd is not None and rd != 0:
            self.reg_file.write(rd, self.mem_wb.mem_data)

        self.instruction_count += 1

    def _stage_MEM(self, new_mem_wb: MEM_WB):
        """Memory Access: load from or store to data memory."""
        new_mem_wb.valid       = self.ex_mem.valid
        new_mem_wb.pc          = self.ex_mem.pc
        new_mem_wb.opcode      = self.ex_mem.opcode
        new_mem_wb.rd          = self.ex_mem.rd
        new_mem_wb.alu_result  = self.ex_mem.alu_result
        new_mem_wb.instruction = self.ex_mem.instruction
        new_mem_wb.mem_data    = 0

        if not self.ex_mem.valid:
            return False, 0   # (branch_taken, branch_target)

        opcode = self.ex_mem.opcode

        if opcode == "lw":
            new_mem_wb.mem_data = self.memory.load_word(self.ex_mem.alu_result)
        elif opcode == "sw":
            self.memory.store_word(self.ex_mem.alu_result, self.ex_mem.rs2_val)

        # Branch resolution (we resolve branches after EX)
        branch_taken = False
        branch_target = 0
        if opcode == "beq" and self.ex_mem.zero_flag:
            branch_taken = True
            branch_target = self.ex_mem.pc + self.ex_mem.imm

        return branch_taken, branch_target

    def _stage_EX(self, new_ex_mem: EX_MEM):
        """Execute: perform ALU operation."""
        new_ex_mem.valid       = self.id_ex.valid
        new_ex_mem.pc          = self.id_ex.pc
        new_ex_mem.opcode      = self.id_ex.opcode
        new_ex_mem.rd          = self.id_ex.rd
        new_ex_mem.rs2_val     = self.id_ex.rs2_val
        new_ex_mem.imm         = self.id_ex.imm
        new_ex_mem.instruction = self.id_ex.instruction
        new_ex_mem.alu_result  = 0
        new_ex_mem.zero_flag   = False

        if not self.id_ex.valid:
            return

        opcode  = self.id_ex.opcode
        rs1_val = self._get_forwarded_value(self.id_ex.rs1, self.id_ex.rs1_val)
        rs2_val = self._get_forwarded_value(self.id_ex.rs2, self.id_ex.rs2_val)
        new_ex_mem.rs2_val = rs2_val   # update forwarded value for sw

        if opcode == "add":
            new_ex_mem.alu_result, new_ex_mem.zero_flag = self.alu.operate(rs1_val, rs2_val, "ADD")
        elif opcode == "sub":
            new_ex_mem.alu_result, new_ex_mem.zero_flag = self.alu.operate(rs1_val, rs2_val, "SUB")
        elif opcode == "lw":
            new_ex_mem.alu_result, _ = self.alu.operate(rs1_val, self.id_ex.imm, "ADD")
        elif opcode == "sw":
            new_ex_mem.alu_result, _ = self.alu.operate(rs1_val, self.id_ex.imm, "ADD")
        elif opcode == "beq":
            _, new_ex_mem.zero_flag = self.alu.operate(rs1_val, rs2_val, "SUB")

    def _stage_ID(self, new_id_ex: ID_EX, stall: bool):
        """Instruction Decode / Register Read."""
        if stall:
            # Insert a BUBBLE (NOP) into the ID/EX register
            new_id_ex.valid = False
            new_id_ex.instruction = None
            return

        new_id_ex.valid       = self.if_id.valid
        new_id_ex.pc          = self.if_id.pc
        new_id_ex.instruction = self.if_id.instruction

        if not self.if_id.valid:
            return

        decoded = self.decoder.decode(self.if_id.instruction)
        new_id_ex.opcode = decoded["opcode"]
        new_id_ex.rd     = decoded["rd"]
        new_id_ex.rs1    = decoded["rs1"]
        new_id_ex.rs2    = decoded["rs2"]
        new_id_ex.imm    = decoded["imm"]

        # Read registers (forwarding will fix stale values in EX)
        new_id_ex.rs1_val = self.reg_file.read(decoded["rs1"]) if decoded["rs1"] is not None else 0
        new_id_ex.rs2_val = self.reg_file.read(decoded["rs2"]) if decoded["rs2"] is not None else 0

    def _stage_IF(self, new_if_id: IF_ID, stall: bool, flush: bool):
        """Instruction Fetch."""
        if stall:
            # Keep the current IF/ID content (don't advance PC)
            new_if_id.pc          = self.if_id.pc
            new_if_id.instruction = self.if_id.instruction
            new_if_id.valid       = self.if_id.valid
            return

        if flush:
            new_if_id.valid = False
            new_if_id.instruction = None
            return

        instr = self.memory.fetch_instruction(self.pc)
        if instr is not None:
            new_if_id.pc          = self.pc
            new_if_id.instruction = instr
            new_if_id.valid       = True
            self.pc += 4
        else:
            new_if_id.valid       = False
            new_if_id.instruction = None
            self.finished_fetching = True

    # ----------------------------------------------------------
    #  Main simulation loop
    # ----------------------------------------------------------
    def run(self):
        """
        Run the pipeline cycle by cycle until all instructions have
        completed (passed through WB) and no more remain to fetch.
        """
        while True:
            # Check if the pipeline is completely empty
            if (self.finished_fetching
                    and not self.if_id.valid
                    and not self.id_ex.valid
                    and not self.ex_mem.valid
                    and not self.mem_wb.valid):
                break

            self.cycle_count += 1

            # Detect hazards BEFORE doing anything
            load_use_stall = self._detect_load_use_hazard()

            # Prepare next-cycle pipeline register buffers
            new_if_id  = IF_ID()
            new_id_ex  = ID_EX()
            new_ex_mem = EX_MEM()
            new_mem_wb = MEM_WB()

            # --- Run stages in REVERSE order ---
            # WB  (uses mem_wb)
            self._stage_WB()

            # MEM (uses ex_mem -> writes new_mem_wb)
            branch_taken, branch_target = self._stage_MEM(new_mem_wb)

            # EX  (uses id_ex -> writes new_ex_mem)
            self._stage_EX(new_ex_mem)

            # ID  (uses if_id -> writes new_id_ex)
            self._stage_ID(new_id_ex, stall=load_use_stall)

            # Handle branch flush: if branch is taken, flush
            # whatever is in IF/ID, ID/EX, and the EX result (wrong instructions)
            flush = False
            if branch_taken:
                self.pc = branch_target
                new_if_id.valid  = False
                new_id_ex.valid  = False
                new_ex_mem.valid = False     # also flush the EX result
                new_if_id.instruction = None
                new_id_ex.instruction = None
                new_ex_mem.instruction = None
                flush = True
                self.flush_count += 1

            # IF  (fetches next instruction -> writes new_if_id)
            if not flush:
                self._stage_IF(new_if_id, stall=load_use_stall, flush=False)

            if load_use_stall:
                self.stall_count += 1

            # Log the pipeline state for this cycle
            self._log_cycle(load_use_stall, branch_taken)

            # Advance pipeline registers to next cycle
            self.mem_wb = new_mem_wb
            self.ex_mem = new_ex_mem
            if not load_use_stall:
                self.id_ex = new_id_ex
                self.if_id = new_if_id
            else:
                # On a stall: ID/EX gets a bubble, IF/ID keeps its value
                self.id_ex = new_id_ex   # bubble
                # if_id stays the same (already handled in _stage_IF)
                self.if_id = new_if_id

    # ----------------------------------------------------------
    #  Logging
    # ----------------------------------------------------------
    def _log_cycle(self, stall: bool, flush: bool):
        """Record pipeline state for one cycle."""
        # Each key maps to the pipeline register that feeds that stage:
        #   WB  reads from MEM/WB,  MEM reads from EX/MEM,
        #   EX  reads from ID/EX,   ID  reads from IF/ID
        stages = {
            "WB":  self.mem_wb.instruction if self.mem_wb.valid else None,
            "MEM": self.ex_mem.instruction if self.ex_mem.valid else None,
            "EX":  self.id_ex.instruction  if self.id_ex.valid  else None,
            "ID":  self.if_id.instruction  if self.if_id.valid  else None,
        }
        note = ""
        if stall:
            note = "  << STALL (load-use hazard)"
        if flush:
            note = "  << FLUSH (branch taken)"
        self.log.append((self.cycle_count, stages, note))

    def print_trace(self):
        """Print the pipeline diagram cycle by cycle."""
        print("=" * 100)
        print("  5-STAGE PIPELINED PROCESSOR  --  Pipeline Diagram")
        print("=" * 100)
        print(f"  {'Cycle':>5}  |  {'WB':<24} |  {'MEM':<24} |  {'EX':<24} |  {'ID':<24} |  Note")
        print("-" * 115)
        for cycle_num, stages, note in self.log:
            wb  = (stages["WB"]  or "---")[:22].ljust(22)
            mem = (stages["MEM"] or "---")[:22].ljust(22)
            ex  = (stages["EX"]  or "---")[:22].ljust(22)
            idd = (stages["ID"]  or "---")[:22].ljust(22)
            print(f"  {cycle_num:>5}  |  {wb}  |  {mem}  |  {ex}  |  {idd}  |{note}")
        print("-" * 115)
        print(f"  Total cycles       : {self.cycle_count}")
        print(f"  Instructions (WB)  : {self.instruction_count}")
        print(f"  Stalls             : {self.stall_count}")
        print(f"  Flushes            : {self.flush_count}")
        print(f"  CPI                : {self.get_cpi():.2f}")
        print()

    def get_cpi(self) -> float:
        """Cycles Per Instruction."""
        if self.instruction_count == 0:
            return 0.0
        return self.cycle_count / self.instruction_count
