#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import print_function

import argparse
import json
import os
import sys

import serial


BOARD_PORTS = {
    "1004954":
        "/dev/serial/by-id/"
        "usb-Devantech_Ltd._USB-RLY08._1004954-if00",

    "16909399":
        "/dev/serial/by-id/"
        "usb-Devantech_Ltd._USB-RLY08._16909399-if00",
}

BAUDRATE = 19200

MIN_TABLE_RELAY = 2
MAX_TABLE_RELAY = 16


def fail(message):
    print()
    print("ERROR:", message)
    sys.exit(1)


def load_json(path):
    if not os.path.isfile(path):
        fail("Input file not found: {}".format(path))

    with open(path, "r") as f:
        try:
            return json.load(f)
        except Exception as e:
            fail(
                "Failed to parse JSON: {}".format(e)
            )


def logical_to_physical(relay_id):
    """
    Logical Relay mapping:

      R1      = MyCobot suction
                -> NEVER allowed here

      R2-R8   = board 1004954 / ch2-ch8

      R9-R16  = board 16909399 / ch1-ch8
    """

    if relay_id == 1:
        fail(
            "R1 is reserved for MyCobot suction "
            "and cannot be used for table vacuum."
        )

    if 2 <= relay_id <= 8:
        return (
            "1004954",
            relay_id,
        )

    if 9 <= relay_id <= 16:
        return (
            "16909399",
            relay_id - 8,
        )

    fail(
        "Logical Relay R{} is outside "
        "the allowed table range R2-R16."
        .format(relay_id)
    )


def find_fold(preview, requested_fold_index):
    folds = preview.get("folds")

    if not isinstance(folds, list):
        fail("JSON field 'folds' is missing or invalid.")

    if len(folds) == 0:
        fail("No Fold exists in execution preview.")

    if requested_fold_index is None:
        if len(folds) != 1:
            fail(
                "Multiple Folds exist. "
                "Specify --fold-index."
            )

        return folds[0]

    for fold in folds:
        if fold.get("fold_index") == requested_fold_index:
            return fold

    fail(
        "Fold index {} not found."
        .format(requested_fold_index)
    )


def validate_preview(preview, fold):
    if preview.get("schema_version") != 1:
        fail(
            "Unsupported schema_version: {}"
            .format(preview.get("schema_version"))
        )

    if preview.get("all_folds_valid") is not True:
        fail(
            "all_folds_valid is not true. "
            "Real Relay execution is blocked."
        )

    top_duplicates = (
        preview.get("duplicate_relay_ids") or []
    )

    if len(top_duplicates) > 0:
        fail(
            "Duplicate Relay IDs detected: {}"
            .format(top_duplicates)
        )

    if fold.get("mapping_valid") is not True:
        fail(
            "Fold mapping_valid is not true. "
            "block_reasons={}"
            .format(
                fold.get("block_reasons") or []
            )
        )

    unconnected = (
        fold.get("unconnected_hole_ids") or []
    )

    if len(unconnected) > 0:
        fail(
            "Unconnected required Holes: {}"
            .format(unconnected)
        )

    fold_duplicates = (
        fold.get("duplicate_relay_ids") or []
    )

    if len(fold_duplicates) > 0:
        fail(
            "Fold contains duplicate Relay IDs: {}"
            .format(fold_duplicates)
        )

    relay_ids = fold.get("relay_ids")

    if not isinstance(relay_ids, list):
        fail("relay_ids is missing or invalid.")

    if len(relay_ids) == 0:
        fail(
            "No Relay is assigned to this Fold."
        )

    normalized = []

    for relay_id in relay_ids:
        if (
            isinstance(relay_id, bool)
            or not isinstance(relay_id, int)
        ):
            fail(
                "Invalid Relay ID: {}"
                .format(relay_id)
            )

        if (
            relay_id < MIN_TABLE_RELAY
            or relay_id > MAX_TABLE_RELAY
        ):
            fail(
                "R{} is not allowed for table vacuum. "
                "Allowed range is R2-R16."
                .format(relay_id)
            )

        # This also explicitly protects R1
        logical_to_physical(relay_id)

        normalized.append(relay_id)

    if len(normalized) != len(set(normalized)):
        fail(
            "relay_ids itself contains duplicates: {}"
            .format(normalized)
        )

    return sorted(normalized)


def print_plan(fold, relay_ids, command):
    print()
    print("===== VACUUM REAL EXECUTOR PLAN =====")
    print(
        "Fold index:",
        fold.get("fold_index")
    )
    print(
        "Hole IDs:",
        fold.get("hole_ids") or []
    )
    print(
        "Logical Relays:",
        relay_ids
    )
    print(
        "Command:",
        command.upper()
    )

    print()
    print("Physical mapping:")

    for relay_id in relay_ids:
        board_serial, channel = (
            logical_to_physical(relay_id)
        )

        print(
            "  R{} -> board {} / channel {}"
            .format(
                relay_id,
                board_serial,
                channel,
            )
        )


def required_boards(relay_ids):
    boards = set()

    for relay_id in relay_ids:
        board_serial, _ = (
            logical_to_physical(relay_id)
        )
        boards.add(board_serial)

    return sorted(boards)


def preflight_device_paths(relay_ids):
    print()
    print("===== DEVICE PREFLIGHT =====")

    for board_serial in required_boards(
            relay_ids):
        port = BOARD_PORTS[board_serial]

        if not os.path.exists(port):
            fail(
                "Relay board {} not found at {}"
                .format(
                    board_serial,
                    port,
                )
            )

        print(
            "board {}: OK"
            .format(board_serial)
        )

    print("Device preflight: OK")


def execute_relays(relay_ids, command):
    serial_handles = {}

    try:
        for board_serial in required_boards(
                relay_ids):

            port = BOARD_PORTS[board_serial]

            serial_handles[board_serial] = (
                serial.Serial(
                    port,
                    BAUDRATE,
                    timeout=1,
                )
            )

            print(
                "Connected:",
                board_serial,
                "->",
                port,
            )

        for relay_id in relay_ids:
            board_serial, channel = (
                logical_to_physical(relay_id)
            )

            ser = serial_handles[
                board_serial
            ]

            if command == "on":
                cmd = 100 + channel
            else:
                cmd = 110 + channel

            ser.write(bytes([cmd]))
            ser.flush()

            print(
                "R{} -> {} "
                "(board {} / ch{})"
                .format(
                    relay_id,
                    command.upper(),
                    board_serial,
                    channel,
                )
            )

    finally:
        for ser in serial_handles.values():
            try:
                ser.close()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Real-side executor for table vacuum "
            "Relays generated by the Unity "
            "Sim-to-Real Interface."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "vacuum_execution_preview.json"
        ),
    )

    parser.add_argument(
        "--fold-index",
        type=int,
        default=None,
        help=(
            "Fold index to use. Required when "
            "the preview contains multiple Folds."
        ),
    )

    parser.add_argument(
        "--command",
        required=True,
        choices=[
            "on",
            "off",
        ],
        help="Vacuum Relay command.",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Actually operate physical Relays. "
            "Without this option, validation and "
            "dry-run only."
        ),
    )

    args = parser.parse_args()

    preview = load_json(
        os.path.abspath(args.input)
    )

    fold = find_fold(
        preview,
        args.fold_index,
    )

    relay_ids = validate_preview(
        preview,
        fold,
    )

    print_plan(
        fold,
        relay_ids,
        args.command,
    )

    preflight_device_paths(
        relay_ids
    )

    if not args.execute:
        print()
        print(
            "===== DRY-RUN COMPLETE ====="
        )
        print(
            "No Relay command was sent."
        )
        return

    confirmation = (
        "EXECUTE VACUUM {} FOLD {}"
        .format(
            args.command.upper(),
            fold.get("fold_index"),
        )
    )

    print()
    print(
        "WARNING: THIS WILL OPERATE "
        "PHYSICAL VACUUM RELAYS."
    )
    print(
        "Type exactly:"
    )
    print(
        confirmation
    )

    try:
        answer = input("> ")
    except KeyboardInterrupt:
        fail("Execution cancelled.")

    if answer != confirmation:
        fail(
            "Execution cancelled: confirmation "
            "text did not match."
        )

    print()
    print(
        "===== VACUUM EXECUTION START ====="
    )

    execute_relays(
        relay_ids,
        args.command,
    )

    print()
    print(
        "===== VACUUM EXECUTION SUCCESS ====="
    )


if __name__ == "__main__":
    main()
