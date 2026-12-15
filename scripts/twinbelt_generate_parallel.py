"""Collect successful TwinBelt episodes (waist + both arms, 49 DOF), several headless Isaac Sims at once.

shop2_generate_parallel.py with another simulator script and item list: same options, output folders, resume and stop rules.
  python twinbelt_generate_parallel.py --out DIR --per-item 40 --workers 3 --max-vram-gb 14
Stop: kill the process tree; the same command resumes (it counts the saved episodes).
"""
from pathlib import Path

import shop2_generate_parallel as G

G.SIM = Path(__file__).with_name("twinbelt_shop_sim.py")     # sets its own robot, scene and switches
G.TARGETS = ("coca_cola", "pepsi", "lime_soda", "milk_carton", "snack_box", "yakult", "brown_coffee", "water_bottle")
G.SEEDS_PER_TARGET = 3_750                                    # 8 blocks in 10000..39999 (train seeds of the src app)
G.SWITCHES = {"SHOP2_LIGHT_RAND": "1", "PYTHONIOENCODING": "utf-8"}

if __name__ == "__main__":
    G.main()
