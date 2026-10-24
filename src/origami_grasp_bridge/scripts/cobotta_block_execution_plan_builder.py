#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import sys


def fail(msg):
    print("ERROR:", msg)
    sys.exit(1)


def load_json(path):
    if not os.path.isfile(path):
        fail("Input file not found: {}".format(path))

    with open(path, "r") as f:
        return json.load(f)


def find_block_index(blocks, name):
    for i, block in enumerate(blocks):
        if block.get("name") == name:
            return i

    fail("Block not found: {}".format(name))


def insertion_slot(blocks, after_name):
    # slot 0 = sequence start
    if after_name == "START":
        return 0

    idx = find_block_index(
        blocks,
        after_name,
    )

    # insert after this block
    return idx + 1


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        help="block_sequence.json",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="block_execution_plan.json",
    )

    parser.add_argument(
        "--vacuum-on-after",
        required=True,
        help=(
            "START or block name after which "
            "VACUUM_ON is inserted"
        ),
    )

    parser.add_argument(
        "--vacuum-off-after",
        required=True,
        help=(
            "START or block name after which "
            "VACUUM_OFF is inserted"
        ),
    )

    args = parser.parse_args()

    input_path = os.path.abspath(
        args.input
    )

    output_path = os.path.abspath(
        args.output
    )

    data = load_json(
        input_path
    )

    blocks = data.get("blocks")

    if not isinstance(blocks, list):
        fail(
            "Input does not contain blocks list."
        )

    on_slot = insertion_slot(
        blocks,
        args.vacuum_on_after,
    )

    off_slot = insertion_slot(
        blocks,
        args.vacuum_off_after,
    )

    if on_slot >= off_slot:
        fail(
            "VACUUM_ON must be placed before "
            "VACUUM_OFF."
        )

    plan = []

    for slot in range(
        len(blocks) + 1
    ):
        if slot == on_slot:
            plan.append({
                "type": "VACUUM_EVENT",
                "name": "VACUUM_ON",
                "command": "ON",
            })

        if slot == off_slot:
            plan.append({
                "type": "VACUUM_EVENT",
                "name": "VACUUM_OFF",
                "command": "OFF",
            })

        if slot < len(blocks):
            source = blocks[slot]

            plan.append({
                "type":
                    source.get("type"),
                "name":
                    source.get("name"),
                "source_block_index":
                    source.get(
                        "block_index"
                    ),
            })

    for i, item in enumerate(plan):
        item["plan_index"] = i

    output = {
        "schema_version": 1,
        "sequence_type":
            "cobotta_vacuum_block_execution_plan",
        "source_block_sequence_file":
            input_path,
        "vacuum_on_after":
            args.vacuum_on_after,
        "vacuum_off_after":
            args.vacuum_off_after,
        "plan": plan,
    }

    output_dir = os.path.dirname(
        output_path
    )

    if output_dir:
        os.makedirs(
            output_dir,
            exist_ok=True,
        )

    with open(output_path, "w") as f:
        json.dump(
            output,
            f,
            indent=2,
        )

    print()
    print(
        "===== BLOCK EXECUTION PLAN ====="
    )

    for item in plan:
        print(
            "{:02d}  {:22s}  {}"
            .format(
                item["plan_index"],
                item["name"],
                item["type"],
            )
        )

    print()
    print(
        "Created:",
        output_path
    )


if __name__ == "__main__":
    main()
