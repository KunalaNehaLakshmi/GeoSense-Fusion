"""Generate (or resume generating) the synthetic benchmark; each sequence is cached atomically."""
import argparse, sys
sys.path.insert(0, "src")
from geosense.experiments.dataset import build_all
p = argparse.ArgumentParser(); p.add_argument("--cache", default="data/processed/synthetic"); p.add_argument("--splits", nargs="*")
a = p.parse_args(); build_all(a.cache, a.splits)
print("done")
