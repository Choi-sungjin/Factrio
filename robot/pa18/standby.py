"""Install copies of this entry point as ~/api_grasp/standby.py and jog.py."""
import importlib
from pathlib import Path
import sys

name = Path(__file__).stem
if name not in ("standby", "jog"):
    raise RuntimeError("Install this launcher as standby.py or jog.py.")
if __name__ == "__main__":
    from arm_command_server import main
    raise SystemExit(main("st" if name == "standby" else "jog"))

# Existing code importing either command continues to see the original module API.
sys.modules[__name__] = importlib.import_module(name + "_motion")
