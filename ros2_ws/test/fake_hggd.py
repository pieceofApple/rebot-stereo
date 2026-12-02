#!/usr/bin/env python3
"""Stub HGGD used by the ROS bridge smoke test (no torch required).

It accepts the CLI arguments the bridge passes, but only needs --out.
"""
import argparse
import json
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args, _ = parser.parse_known_args()
    os.makedirs(args.out, exist_ok=True)
    payload = {
        "grasps": [
            {
                # 0.5 m in front of the camera, identity-ish rotation
                "translation": [0.0, 0.0, 0.5],
                "rotation": [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "score": 0.9,
                "width": 0.05,
                "theta": 0.0,
                "gamma": 0.0,
                "beta": 0.0,
                "depth": 0.5,
                "pixel": [32.0, 24.0],
                "segment": 0,
                "source": "fake",
            }
        ],
        "segments": 1,
        "rejected": {},
    }
    with open(os.path.join(args.out, "grasps.json"), "w") as fp:
        json.dump(payload, fp)


if __name__ == "__main__":
    main()