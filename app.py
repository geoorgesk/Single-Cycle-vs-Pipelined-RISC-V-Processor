"""
app.py  --  Flask Web Server for the RISC-V Processor Simulator
================================================================
Serves a web frontend where users can:
  1. Enter RISC-V instructions in a text editor
  2. Define initial memory values
  3. Set clock speeds
  4. Run the simulation and see results in a styled dashboard

Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

from flask import Flask, render_template, request, jsonify
from single_cycle import SingleCycleProcessor
from pipelined import PipelinedProcessor

app = Flask(__name__)


@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/simulate", methods=["POST"])
def simulate():
    """
    Run the simulation with user-provided inputs.
    Expects JSON body with:
      - instructions: list of instruction strings
      - memory: dict of {address: value}  (as string keys from JSON)
      - sc_clock: single-cycle clock speed in GHz
      - pl_clock: pipelined clock speed in GHz
    Returns JSON with all results.
    """
    try:
        data = request.get_json()
        instructions = data.get("instructions", [])
        memory_raw = data.get("memory", {})
        sc_clock = float(data.get("sc_clock", 1.0))
        pl_clock = float(data.get("pl_clock", 1.5))

        # Convert memory keys from strings to integers
        memory = {}
        for k, v in memory_raw.items():
            memory[int(k)] = int(v)

        if not instructions:
            return jsonify({"error": "No instructions provided."}), 400

        # --- Run Single-Cycle Processor ---
        sc = SingleCycleProcessor(instructions, memory)
        sc.run()

        # --- Run Pipelined Processor ---
        pl = PipelinedProcessor(instructions, memory)
        pl.run()

        # --- Build Single-Cycle trace ---
        sc_trace = []
        for line in sc.log:
            sc_trace.append(line.strip())

        # --- Build Pipeline trace ---
        pl_trace = []
        for cycle_num, stages, note in pl.log:
            pl_trace.append({
                "cycle": cycle_num,
                "WB":  stages.get("WB")  or "---",
                "MEM": stages.get("MEM") or "---",
                "EX":  stages.get("EX")  or "---",
                "ID":  stages.get("ID")  or "---",
                "note": note.strip() if note else "",
            })

        # --- Calculate performance ---
        sc_cpi = sc.get_cpi()
        pl_cpi = pl.get_cpi()
        sc_time = sc.cycle_count / sc_clock if sc_clock > 0 else 0
        pl_time = pl.cycle_count / pl_clock if pl_clock > 0 else 0
        speedup = sc_time / pl_time if pl_time > 0 else 0

        # --- Register comparison ---
        sc_regs = sc.reg_file.dump()
        pl_regs = pl.reg_file.dump()
        all_reg_keys = sorted(
            set(list(sc_regs.keys()) + list(pl_regs.keys())),
            key=lambda k: int(k[1:])
        )
        reg_comparison = []
        for reg in all_reg_keys:
            sv = sc_regs.get(reg, 0)
            pv = pl_regs.get(reg, 0)
            reg_comparison.append({
                "register": reg,
                "sc_value": sv,
                "pl_value": pv,
                "match": sv == pv,
            })

        # --- Memory comparison ---
        sc_data = sc.memory.dump_data()
        pl_data = pl.memory.dump_data()
        all_addrs = sorted(set(list(sc_data.keys()) + list(pl_data.keys())))
        mem_comparison = []
        for addr in all_addrs:
            sv = sc_data.get(addr, 0)
            pv = pl_data.get(addr, 0)
            mem_comparison.append({
                "address": addr,
                "sc_value": sv,
                "pl_value": pv,
                "match": sv == pv,
            })

        result = {
            "sc_trace": sc_trace,
            "pl_trace": pl_trace,
            "performance": {
                "sc_instructions": sc.instruction_count,
                "pl_instructions": pl.instruction_count,
                "sc_cycles": sc.cycle_count,
                "pl_cycles": pl.cycle_count,
                "sc_cpi": round(sc_cpi, 2),
                "pl_cpi": round(pl_cpi, 2),
                "sc_clock": sc_clock,
                "pl_clock": pl_clock,
                "sc_period": round(1 / sc_clock, 3) if sc_clock > 0 else 0,
                "pl_period": round(1 / pl_clock, 3) if pl_clock > 0 else 0,
                "sc_time": round(sc_time, 2),
                "pl_time": round(pl_time, 2),
                "pl_stalls": pl.stall_count,
                "pl_flushes": pl.flush_count,
                "speedup": round(speedup, 2),
            },
            "reg_comparison": reg_comparison,
            "mem_comparison": mem_comparison,
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n  RISC-V Processor Simulator")
    print("  Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=True, port=5000)
