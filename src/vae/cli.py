"""vae train --kind ae|vae|cvae|judge --seed S [--epochs E] [--beta B] [--latent D] | report N"""

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(prog="vae")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--kind", choices=["ae", "vae", "cvae", "judge"], default="ae")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--beta", type=float, default=1.0)
    t.add_argument("--latent", type=int, default=2)
    r = sub.add_parser("report")
    r.add_argument("topic", type=int, choices=[1, 2, 3, 4, 5, 6])
    r.add_argument("--out", type=Path, default=Path("docs"))
    a = ap.parse_args()
    if a.cmd == "train":
        from vae import judge, train
        if a.kind == "judge":
            print(judge.get())
        else:
            _, hist = train.get(a.kind, a.seed, a.epochs, a.beta, a.latent)
            print(f"{a.kind} s{a.seed}: val loss per epoch", [round(v, 2) for v in hist["val"]])
    else:
        from vae import report
        getattr(report, f"topic{a.topic}")(a.out)
