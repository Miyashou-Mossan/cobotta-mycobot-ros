#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import sys


ARM_SEGMENT_NAMES = {
    "SAFEZERO_TO_PRE": "SAFEZERO_TO_PRE",
    "PRE_TO_P0_OPEN": "PRE_TO_P0",
    "FOLD_CLOSED": "FOLD",
    "RELEASE_RETREAT": "RELEASE_RETREAT",
    "POST_RELEASE_RETREAT": "POST_RELEASE_RETREAT",
    "RETURN_TO_SAFEZERO": "RETURN_SAFEZERO",
}

GRIPPER_SEGMENT_NAMES = {
    "GRIPPER_CLOSE_AT_P0": "GRIPPER_CLOSE",
    "RELEASED": "GRIPPER_RELEASE",
    "FULL_OPEN": "FULL_OPEN",
}


def fail(msg):
    print("ERROR:", msg)
    sys.exit(1)


def load_json(path):
    if not os.path.isfile(path):
        fail("Input file not found: {}".format(path))

    with open(path, "r") as f:
        return json.load(f)


def split_arm_action(action):
    points = action.get("points", [])

    if not points:
        return []

    groups = []
    start = 0
    current_segment = points[0].get("source_segment")

    for i in range(1, len(points)):
        segment = points[i].get("source_segment")

        if segment != current_segment:
            groups.append(
                (start, i - 1, current_segment)
            )
            start = i
            current_segment = segment

    groups.append(
        (start, len(points) - 1, current_segment)
    )

    result = []

    for start_idx, end_idx, segment in groups:
        point_count = end_idx - start_idx + 1

        # 接続点だけの1点ブロックは実動作ではないため除外
        if point_count < 2:
            print(
                "SKIP one-point ARM group:",
                segment,
                "action_index=",
                action.get("action_index"),
            )
            continue

        block_name = ARM_SEGMENT_NAMES.get(
            segment,
            segment or "UNKNOWN_ARM_SEGMENT",
        )

        result.append({
            "name": block_name,
            "type": "ARM_MOTION",
            "source_action_index":
                action.get("action_index"),
            "source_segment": segment,
            "source_point_start": start_idx,
            "source_point_end": end_idx,
            "source_point_count": point_count,
        })

    return result


def convert_gripper_action(action):
    segment_to = action.get(
        "source_segment_to"
    )

    name = GRIPPER_SEGMENT_NAMES.get(
        segment_to
    )

    if name is None:
        name = "GRIPPER_EVENT"

    return {
        "name": name,
        "type": "GRIPPER_EVENT",
        "source_action_index":
            action.get("action_index"),
        "source_segment_from":
            action.get("source_segment_from"),
        "source_segment_to":
            segment_to,
        "from_m": action.get("from_m"),
        "to_m": action.get("to_m"),
    }


def build_blocks(data):
    actions = data.get("actions")

    if not isinstance(actions, list):
        fail(
            "Input JSON does not contain actions list."
        )

    blocks = []

    for action in actions:
        action_type = action.get("type")

        if action_type == "ARM_MOTION":
            blocks.extend(
                split_arm_action(action)
            )

        elif action_type == "GRIPPER_EVENT":
            blocks.append(
                convert_gripper_action(action)
            )

        else:
            blocks.append({
                "name": action_type,
                "type": action_type,
                "source_action_index":
                    action.get("action_index"),
            })

    for i, block in enumerate(blocks):
        block["block_index"] = i

    return blocks


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        help="Existing generic_sequence_timed.json",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output block_sequence.json",
    )

    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    output_path = os.path.abspath(args.output)

    data = load_json(input_path)
    blocks = build_blocks(data)

    output = {
        "schema_version": 1,
        "sequence_type":
            "cobotta_block_sequence",
        "source_sequence_file":
            input_path,
        "blocks": blocks,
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
    print("===== BLOCK SEQUENCE =====")

    for block in blocks:
        print(
            "{:02d}  {:22s}  {}"
            .format(
                block["block_index"],
                block["name"],
                block["type"],
            )
        )

    print()
    print(
        "Created:",
        output_path
    )


if __name__ == "__main__":
    main()
