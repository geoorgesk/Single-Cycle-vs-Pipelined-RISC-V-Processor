"""
components.py  –  Shared Hardware Components for the RISC-V Simulator
=====================================================================
This file contains the building blocks that both the Single-Cycle and
Pipelined processors use:

    • ALU            – Arithmetic Logic Unit (add, sub, compare)
    • RegisterFile   – 32 general-purpose registers (x0 is always 0)
    • Memory         – Simple byte-addressable memory for instructions & data
    • InstructionDecoder – Parses text instructions like "add x1, x2, x3"

Everything is kept as simple as possible so a first-year student can
follow along.
"""


# ──────────────────────────────────────────────────────────────
#  ALU  –  Arithmetic Logic Unit
# ──────────────────────────────────────────────────────────────
class ALU:
    """
    The ALU performs arithmetic and comparison operations.
    It takes two inputs (a, b) and an operation name, then
    returns (result, zero_flag).

    zero_flag is True when the result is zero – this is used
    by the branch instruction (beq) to decide whether to branch.
    """

    @staticmethod
    def operate(a: int, b: int, operation: str):
        """
        Parameters
        ----------
        a, b       : integer operands
        operation  : one of "ADD", "SUB"

        Returns
        -------
        (result, zero_flag)
        """
        if operation == "ADD":
            result = a + b
        elif operation == "SUB":
            result = a - b
        else:
            raise ValueError(f"Unknown ALU operation: {operation}")

        zero_flag = (result == 0)
        return result, zero_flag


# ──────────────────────────────────────────────────────────────
#  Register File  –  32 registers, x0 is hardwired to 0
# ──────────────────────────────────────────────────────────────
class RegisterFile:
    """
    RISC-V has 32 integer registers named x0 … x31.
    x0 is special: it always reads as 0 and writes are ignored.
    """

    def __init__(self):
        # Create 32 registers, all initialised to 0
        self.registers = [0] * 32

    def read(self, reg_number: int) -> int:
        """Read the value stored in register `reg_number`."""
        if reg_number < 0 or reg_number > 31:
            raise ValueError(f"Invalid register: x{reg_number}")
        return self.registers[reg_number]

    def write(self, reg_number: int, value: int):
        """
        Write `value` into register `reg_number`.
        Writes to x0 are silently ignored (x0 is always 0).
        """
        if reg_number == 0:
            return          # x0 can never be changed
        if reg_number < 0 or reg_number > 31:
            raise ValueError(f"Invalid register: x{reg_number}")
        self.registers[reg_number] = value

    def dump(self) -> dict:
        """Return a dictionary of all non-zero registers (for display)."""
        return {f"x{i}": v for i, v in enumerate(self.registers) if v != 0}


# ──────────────────────────────────────────────────────────────
#  Memory  –  Simple word-addressable memory
# ──────────────────────────────────────────────────────────────
class Memory:
    """
    A very simple memory model.
    • Instructions are stored in a list (one string per word).
    • Data is stored in a dictionary mapping addresses → values.
    • Addresses are word-aligned (multiples of 4).
    """

    def __init__(self, instructions: list[str], data: dict[int, int] = None):
        """
        Parameters
        ----------
        instructions : list of instruction strings, one per word
        data         : optional dict mapping word-aligned addresses to values
        """
        self.instructions = list(instructions)      # copy the list
        self.data = dict(data) if data else {}       # copy or empty

    def fetch_instruction(self, pc: int) -> str:
        """
        Fetch the instruction at program-counter value `pc`.
        PC is a byte address (0, 4, 8, …), so the index = pc // 4.
        """
        index = pc // 4
        if 0 <= index < len(self.instructions):
            return self.instructions[index]
        return None     # end of program

    def load_word(self, address: int) -> int:
        """Read a 32-bit word from data memory at `address`."""
        return self.data.get(address, 0)    # default to 0 if uninitialised

    def store_word(self, address: int, value: int):
        """Write a 32-bit word to data memory at `address`."""
        self.data[address] = value

    def dump_data(self) -> dict:
        """Return a copy of the data memory (for display)."""
        return dict(self.data)


# ──────────────────────────────────────────────────────────────
#  Instruction Decoder
# ──────────────────────────────────────────────────────────────
class InstructionDecoder:
    """
    Parses a human-readable RISC-V instruction string and returns
    a dictionary with the decoded fields.

    Supported formats:
        R-type :  add  x1, x2, x3     →  rd=1, rs1=2, rs2=3
                  sub  x1, x2, x3
        I-type :  lw   x1, 0(x2)      →  rd=1, rs1=2, imm=0
        S-type :  sw   x1, 0(x2)      →  rs1=2, rs2=1, imm=0
        B-type :  beq  x1, x2, 8      →  rs1=1, rs2=2, imm=8

    Returns a dict like:
        {"opcode": "add", "rd": 1, "rs1": 2, "rs2": 3, "imm": None}
    """

    @staticmethod
    def decode(instruction: str) -> dict:
        """Parse one instruction string and return a field dictionary."""

        # Remove commas and extra whitespace, then split into tokens
        # Example: "add x1, x2, x3" → ["add", "x1", "x2", "x3"]
        cleaned = instruction.replace(",", " ").strip()
        tokens = cleaned.split()

        opcode = tokens[0].lower()
        result = {
            "opcode": opcode,
            "rd": None,
            "rs1": None,
            "rs2": None,
            "imm": None,
        }

        def parse_reg(token: str) -> int:
            """Convert 'x5' → 5, 'x0' → 0, etc."""
            return int(token.strip().lower().replace("x", ""))

        if opcode in ("add", "sub"):
            # add x1, x2, x3
            result["rd"]  = parse_reg(tokens[1])
            result["rs1"] = parse_reg(tokens[2])
            result["rs2"] = parse_reg(tokens[3])

        elif opcode == "lw":
            # lw x1, 0(x2)  →  tokens might be ["lw", "x1", "0(x2)"]
            result["rd"] = parse_reg(tokens[1])
            # Parse the "offset(base)" part
            offset_base = tokens[2]                    # e.g. "0(x2)"
            offset_str, base_str = offset_base.split("(")
            result["imm"] = int(offset_str)
            result["rs1"] = parse_reg(base_str.replace(")", ""))

        elif opcode == "sw":
            # sw x1, 0(x2)  →  rs2=x1 (value to store), rs1=x2 (base)
            result["rs2"] = parse_reg(tokens[1])       # source register
            offset_base = tokens[2]
            offset_str, base_str = offset_base.split("(")
            result["imm"] = int(offset_str)
            result["rs1"] = parse_reg(base_str.replace(")", ""))

        elif opcode == "beq":
            # beq x1, x2, 8   (immediate is a byte offset)
            result["rs1"] = parse_reg(tokens[1])
            result["rs2"] = parse_reg(tokens[2])
            result["imm"] = int(tokens[3])

        else:
            raise ValueError(f"Unsupported instruction: {instruction}")

        return result
