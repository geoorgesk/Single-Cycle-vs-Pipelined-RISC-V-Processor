"""
single_cycle.py  --  Single-Cycle RISC-V Processor Simulator
============================================================
In a single-cycle processor, every instruction completes in exactly
ONE clock cycle.  This is the simplest design: each cycle performs
all five steps (Fetch -> Decode -> Execute -> Memory -> Write-Back)
before moving on to the next instruction.

Advantage  : Simple design, CPI is always 1.0
Disadvantage: The clock period must be long enough for the slowest
              instruction (usually `lw`), wasting time on faster ones.
"""

from components import ALU, RegisterFile, Memory, InstructionDecoder


class SingleCycleProcessor:
    """Simulates a single-cycle RISC-V processor."""

    def __init__(self, instructions: list[str], data_memory: dict[int, int] = None):
        """
        Parameters
        ----------
        instructions : list of RISC-V instruction strings
        data_memory  : optional initial data memory contents {address: value}
        """
        self.memory    = Memory(instructions, data_memory)
        self.reg_file  = RegisterFile()
        self.alu       = ALU()
        self.decoder   = InstructionDecoder()

        self.pc = 0                # Program Counter (byte address)
        self.cycle_count = 0       # Total clock cycles used
        self.instruction_count = 0 # Total instructions executed
        self.log = []              # Stores a trace of what happened each cycle

    # -- Main simulation loop --
    def run(self):
        """
        Execute the entire program, one instruction per cycle,
        until there are no more instructions to fetch.
        """
        while True:
            # -- FETCH --
            instruction_text = self.memory.fetch_instruction(self.pc)
            if instruction_text is None:
                break  # No more instructions -> program finished

            self.cycle_count += 1
            self.instruction_count += 1

            # -- DECODE --
            decoded = self.decoder.decode(instruction_text)
            opcode = decoded["opcode"]

            # Read source registers
            rs1_val = self.reg_file.read(decoded["rs1"]) if decoded["rs1"] is not None else 0
            rs2_val = self.reg_file.read(decoded["rs2"]) if decoded["rs2"] is not None else 0

            # -- EXECUTE --
            alu_result = 0
            zero_flag = False
            branch_taken = False

            if opcode == "add":
                alu_result, zero_flag = self.alu.operate(rs1_val, rs2_val, "ADD")

            elif opcode == "sub":
                alu_result, zero_flag = self.alu.operate(rs1_val, rs2_val, "SUB")

            elif opcode == "lw":
                # Calculate memory address = base register + offset
                alu_result, _ = self.alu.operate(rs1_val, decoded["imm"], "ADD")

            elif opcode == "sw":
                # Calculate memory address = base register + offset
                alu_result, _ = self.alu.operate(rs1_val, decoded["imm"], "ADD")

            elif opcode == "beq":
                # Compare rs1 and rs2 by subtracting
                _, zero_flag = self.alu.operate(rs1_val, rs2_val, "SUB")
                branch_taken = zero_flag   # Branch if they are equal

            # -- MEMORY ACCESS --
            mem_read_data = 0
            if opcode == "lw":
                mem_read_data = self.memory.load_word(alu_result)
            elif opcode == "sw":
                self.memory.store_word(alu_result, rs2_val)

            # -- WRITE BACK --
            if opcode in ("add", "sub"):
                self.reg_file.write(decoded["rd"], alu_result)
            elif opcode == "lw":
                self.reg_file.write(decoded["rd"], mem_read_data)

            # -- Update PC --
            if branch_taken:
                self.pc = self.pc + decoded["imm"]
            else:
                self.pc += 4    # Next instruction (4 bytes ahead)

            # -- Log this cycle --
            entry = (
                f"  Cycle {self.cycle_count:>3}  |  PC={self.pc - (decoded['imm'] if branch_taken else 4):>3}  "
                f"|  {instruction_text:<25}"
            )
            if opcode in ("add", "sub"):
                entry += f"|  x{decoded['rd']} = {alu_result}"
            elif opcode == "lw":
                entry += f"|  x{decoded['rd']} = Mem[{alu_result}] = {mem_read_data}"
            elif opcode == "sw":
                entry += f"|  Mem[{alu_result}] = {rs2_val}"
            elif opcode == "beq":
                entry += f"|  {'TAKEN -> PC=' + str(self.pc) if branch_taken else 'NOT taken'}"
            self.log.append(entry)

    # -- Pretty-print the execution trace --
    def print_trace(self):
        """Print step-by-step execution log."""
        print("=" * 80)
        print("  SINGLE-CYCLE PROCESSOR  --  Execution Trace")
        print("=" * 80)
        header = f"  {'Cycle':>7}  |  {'PC':>5}  |  {'Instruction':<25}|  Result"
        print(header)
        print("-" * 80)
        for line in self.log:
            print(line)
        print("-" * 80)
        print(f"  Total cycles      : {self.cycle_count}")
        print(f"  Total instructions: {self.instruction_count}")
        print(f"  CPI               : {self.get_cpi():.2f}")
        print()

    def get_cpi(self) -> float:
        """Cycles Per Instruction = total cycles / instructions executed."""
        if self.instruction_count == 0:
            return 0.0
        return self.cycle_count / self.instruction_count
