import argparse, sys
sys.path.insert(0, "src")
from geosense.experiments.benchmark import run
p = argparse.ArgumentParser(); p.add_argument("--epochs", type=int, default=20); p.add_argument("--seeds", type=int, nargs="*", default=[0])
a = p.parse_args(); run(epochs=a.epochs, seeds=tuple(a.seeds), log=lambda s: print(s, flush=True)); print("benchmark done")
