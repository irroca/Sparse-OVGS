"""Fit the same frozen dual recipe to the untouched stage-four test scenes."""
import argparse

if __name__ == "__main__":
    from train_stage4 import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["ycbv_52", "ycbv_53"])
    run(parser.parse_args().scene)
