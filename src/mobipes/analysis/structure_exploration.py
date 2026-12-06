"""Compatibility entry point for the screening and relaxation workflows."""
import argparse

from . import constrained_relaxation, low_energy_screening
from .cluster_figure_utils import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screening", "structure", "objective-example", "plot"))
    parser.add_argument("--nve", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "screening":
        low_energy_screening.screening()
    elif args.stage == "structure":
        constrained_relaxation.structure(args.nve)
    elif args.stage == "objective-example":
        constrained_relaxation.objective_example()
    else:
        low_energy_screening.plot()
        constrained_relaxation.plot()


if __name__ == "__main__":
    main()
