#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import print_function

import argparse
import json
import math
import os
import sys

import actionlib
import moveit_commander
import rospy
import yaml

from actionlib_msgs.msg import GoalStatus
from control_msgs.msg import (
    GripperCommandAction,
    GripperCommandGoal,
)
from moveit_msgs.msg import RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from std_msgs.msg import Bool


EXTERNAL_JOINT_NAMES = [
    "cobotta_joint_1",
    "cobotta_joint_2",
    "cobotta_joint_3",
    "cobotta_joint_4",
    "cobotta_joint_5",
    "cobotta_joint_6",
]

ROBOT_JOINT_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
]

GRIPPER_ACTION = "/cobotta/gripper_action"

DEFAULT_START_TOLERANCE_RAD = 0.01
DEFAULT_END_TOLERANCE_RAD = 0.01
DEFAULT_GRIPPER_EFFORT = 6.0
DEFAULT_GRIPPER_TIMEOUT_SEC = 20.0
MAX_TRAJECTORY_POINTS = 512

GRIPPER_MIN_M = 0.0
GRIPPER_MAX_M = 0.015


def fail(message):
    raise RuntimeError(message)


def finite(value):
    value = float(value)
    return not math.isnan(value) and not math.isinf(value)


def duration_to_sec(value):
    if not isinstance(value, dict):
        fail("time_from_start must be a dictionary")

    return (
        float(value.get("secs", 0))
        + float(value.get("nsecs", 0)) * 1.0e-9
    )


def load_json(path):
    path = os.path.abspath(
        os.path.expanduser(path)
    )

    with open(path, "r") as f:
        data = json.load(f)

    return data, path


def resolve_trajectory_path(
    trajectory_file,
    sequence_path,
    trajectory_dir,
):
    candidates = []

    if trajectory_file:
        candidates.append(
            os.path.expanduser(
                str(trajectory_file)
            )
        )

    basename = os.path.basename(
        str(trajectory_file)
    )

    if trajectory_dir:
        candidates.append(
            os.path.join(
                os.path.abspath(
                    os.path.expanduser(
                        trajectory_dir
                    )
                ),
                basename,
            )
        )

    candidates.append(
        os.path.join(
            os.path.dirname(sequence_path),
            basename,
        )
    )

    for candidate in candidates:
        candidate = os.path.abspath(candidate)

        if os.path.isfile(candidate):
            return candidate

    fail(
        "Trajectory file not found. "
        "Original={} basename={} searched={}".format(
            trajectory_file,
            basename,
            candidates,
        )
    )


def load_timed_trajectory(
    trajectory_file,
    sequence_path,
    trajectory_dir,
):
    path = resolve_trajectory_path(
        trajectory_file,
        sequence_path,
        trajectory_dir,
    )

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        fail(
            "Invalid YAML root: {}".format(path)
        )

    jt = data.get("joint_trajectory")

    if not isinstance(jt, dict):
        fail(
            "Missing joint_trajectory: {}".format(
                path
            )
        )

    names = list(
        jt.get("joint_names", [])
    )

    if names != EXTERNAL_JOINT_NAMES:
        fail(
            "Unexpected joint_names in {}\n"
            "Expected: {}\n"
            "Actual:   {}".format(
                path,
                EXTERNAL_JOINT_NAMES,
                names,
            )
        )

    points = list(
        jt.get("points", [])
    )

    if len(points) < 2:
        fail(
            "Trajectory needs at least 2 points: "
            "{}".format(path)
        )

    if len(points) > MAX_TRAJECTORY_POINTS:
        fail(
            "Trajectory has {} points; maximum is {}: "
            "{}".format(
                len(points),
                MAX_TRAJECTORY_POINTS,
                path,
            )
        )

    previous_time = None

    for i, point in enumerate(points):

        for key in [
            "positions",
            "velocities",
            "accelerations",
        ]:
            values = list(
                point.get(key, [])
            )

            if len(values) != 6:
                fail(
                    "{} point {} {} length={} "
                    "(expected 6)".format(
                        path,
                        i,
                        key,
                        len(values),
                    )
                )

            for value in values:
                if not finite(value):
                    fail(
                        "Non-finite {} at point {} in "
                        "{}".format(
                            key,
                            i,
                            path,
                        )
                    )

        t = duration_to_sec(
            point.get(
                "time_from_start",
                {}
            )
        )

        if t < 0.0:
            fail(
                "Negative time at point {} in {}".format(
                    i,
                    path,
                )
            )

        if (
            previous_time is not None
            and t <= previous_time
        ):
            fail(
                "Non-increasing time at point {} in "
                "{}".format(
                    i,
                    path,
                )
            )

        previous_time = t

    return {
        "path": path,
        "joint_names": names,
        "points": points,
        "duration_sec": previous_time,
    }


def make_robot_trajectory(trajectory):
    msg = RobotTrajectory()

    msg.joint_trajectory.joint_names = list(
        ROBOT_JOINT_NAMES
    )

    for source_point in trajectory["points"]:
        point = JointTrajectoryPoint()

        point.positions = list(
            source_point["positions"]
        )

        point.velocities = list(
            source_point["velocities"]
        )

        point.accelerations = list(
            source_point["accelerations"]
        )

        if "effort" in source_point:
            point.effort = list(
                source_point.get("effort", [])
            )

        t = source_point[
            "time_from_start"
        ]

        point.time_from_start = rospy.Duration(
            int(t.get("secs", 0)),
            int(t.get("nsecs", 0)),
        )

        msg.joint_trajectory.points.append(
            point
        )

    return msg


def max_joint_difference(
    actual,
    target,
):
    if len(actual) != 6 or len(target) != 6:
        fail(
            "Joint vector length must be 6"
        )

    differences = [
        abs(float(a) - float(b))
        for a, b in zip(actual, target)
    ]

    index = max(
        range(6),
        key=lambda i: differences[i],
    )

    return {
        "max_difference": differences[index],
        "joint_index": index,
        "joint_name": ROBOT_JOINT_NAMES[index],
        "differences": differences,
    }


def validate_gripper_position(value):
    value = float(value)

    if not finite(value):
        fail(
            "Non-finite gripper position"
        )

    if (
        value < GRIPPER_MIN_M
        or value > GRIPPER_MAX_M
    ):
        fail(
            "Gripper position out of range: {} "
            "(allowed {} to {})".format(
                value,
                GRIPPER_MIN_M,
                GRIPPER_MAX_M,
            )
        )

    return value


class RealSequenceExecutor(object):

    def __init__(
        self,
        input_file,
        trajectory_dir,
        start_tolerance_rad,
        end_tolerance_rad,
        gripper_effort,
        gripper_timeout_sec,
        execute,
    ):
        self.data, self.sequence_path = (
            load_json(input_file)
        )

        self.trajectory_dir = trajectory_dir

        self.start_tolerance_rad = float(
            start_tolerance_rad
        )

        self.end_tolerance_rad = float(
            end_tolerance_rad
        )

        self.gripper_effort = float(
            gripper_effort
        )

        self.gripper_timeout_sec = float(
            gripper_timeout_sec
        )

        self.execute_enabled = bool(execute)

        if self.start_tolerance_rad <= 0.0:
            fail(
                "start_tolerance_rad must be > 0"
            )

        if self.end_tolerance_rad <= 0.0:
            fail(
                "end_tolerance_rad must be > 0"
            )

        if not (
            6.0
            <= self.gripper_effort
            <= 20.0
        ):
            fail(
                "gripper_effort must be between "
                "6.0 and 20.0"
            )

        actions = self.data.get("actions")

        if not isinstance(actions, list):
            fail(
                "Sequence missing actions list"
            )

        if not actions:
            fail(
                "Sequence has no actions"
            )

        self.actions = actions

        source_names = list(
            self.data.get(
                "joint_names",
                []
            )
        )

        if source_names != EXTERNAL_JOINT_NAMES:
            fail(
                "Unexpected sequence joint_names\n"
                "Expected: {}\n"
                "Actual:   {}".format(
                    EXTERNAL_JOINT_NAMES,
                    source_names,
                )
            )

        self.prepared_actions = []

        moveit_commander.roscpp_initialize(
            sys.argv
        )

        self.group = (
            moveit_commander.MoveGroupCommander(
                "arm"
            )
        )

        self.gripper_client = (
            actionlib.SimpleActionClient(
                GRIPPER_ACTION,
                GripperCommandAction,
            )
        )

    def prepare_all_actions(self):
        print("=" * 78)
        print(
            "COBOTTA Generic Real Sequence Executor"
        )
        print("=" * 78)
        print(
            "sequence:",
            self.sequence_path,
        )
        print(
            "actions :",
            len(self.actions),
        )
        print()

        expected_index = 0

        for action in self.actions:

            if not isinstance(action, dict):
                fail(
                    "Action must be a dictionary"
                )

            action_index = int(
                action.get(
                    "action_index",
                    -1,
                )
            )

            if action_index != expected_index:
                fail(
                    "Unexpected action_index {} "
                    "(expected {})".format(
                        action_index,
                        expected_index,
                    )
                )

            expected_index += 1

            action_type = action.get("type")

            if action_type == "ARM_MOTION":

                timing = action.get(
                    "timing",
                    {}
                )

                trajectory_file = timing.get(
                    "trajectory_file"
                )

                if not trajectory_file:
                    fail(
                        "ARM_MOTION {} missing "
                        "timing.trajectory_file".format(
                            action_index
                        )
                    )

                trajectory = (
                    load_timed_trajectory(
                        trajectory_file,
                        self.sequence_path,
                        self.trajectory_dir,
                    )
                )

                robot_trajectory = (
                    make_robot_trajectory(
                        trajectory
                    )
                )

                prepared = {
                    "type": "ARM_MOTION",
                    "action_index": action_index,
                    "trajectory": trajectory,
                    "robot_trajectory":
                        robot_trajectory,
                    "start_positions": list(
                        trajectory["points"][0][
                            "positions"
                        ]
                    ),
                    "end_positions": list(
                        trajectory["points"][-1][
                            "positions"
                        ]
                    ),
                }

                self.prepared_actions.append(
                    prepared
                )

                print(
                    "[{}] ARM_MOTION  points={} "
                    "duration={:.6f}s".format(
                        action_index,
                        len(
                            trajectory["points"]
                        ),
                        trajectory[
                            "duration_sec"
                        ],
                    )
                )

                print(
                    "    file:",
                    trajectory["path"],
                )

            elif action_type == "GRIPPER_EVENT":

                from_m = (
                    validate_gripper_position(
                        action["from_m"]
                    )
                )

                to_m = (
                    validate_gripper_position(
                        action["to_m"]
                    )
                )

                prepared = {
                    "type": "GRIPPER_EVENT",
                    "action_index": action_index,
                    "from_m": from_m,
                    "to_m": to_m,
                }

                self.prepared_actions.append(
                    prepared
                )

                print(
                    "[{}] GRIPPER_EVENT "
                    "{:.6f} -> {:.6f} m".format(
                        action_index,
                        from_m,
                        to_m,
                    )
                )

            elif action_type == "WAIT":

                duration_sec = float(
                    action["duration_sec"]
                )

                if (
                    not finite(duration_sec)
                    or duration_sec <= 0.0
                ):
                    fail(
                        "Invalid WAIT duration"
                    )

                self.prepared_actions.append(
                    {
                        "type": "WAIT",
                        "action_index":
                            action_index,
                        "duration_sec":
                            duration_sec,
                    }
                )

                print(
                    "[{}] WAIT {:.3f}s".format(
                        action_index,
                        duration_sec,
                    )
                )

            elif action_type == "SYNC_EVENT":

                message_type = action.get(
                    "message_type",
                    "std_msgs/Bool",
                )

                if message_type != "std_msgs/Bool":
                    fail(
                        "Only std_msgs/Bool "
                        "SYNC_EVENT is supported"
                    )

                expected_value = action.get(
                    "expected_value"
                )

                if not isinstance(
                    expected_value,
                    bool,
                ):
                    fail(
                        "SYNC_EVENT expected_value "
                        "must be bool"
                    )

                timeout_sec = float(
                    action["timeout_sec"]
                )

                if timeout_sec <= 0.0:
                    fail(
                        "SYNC_EVENT timeout must "
                        "be > 0"
                    )

                self.prepared_actions.append(
                    {
                        "type": "SYNC_EVENT",
                        "action_index":
                            action_index,
                        "topic":
                            str(action["topic"]),
                        "expected_value":
                            expected_value,
                        "timeout_sec":
                            timeout_sec,
                    }
                )

                print(
                    "[{}] SYNC_EVENT {}".format(
                        action_index,
                        action["topic"],
                    )
                )

            else:
                fail(
                    "Unsupported action type: "
                    "{}".format(action_type)
                )

        print()
        print(
            "All actions passed static validation."
        )

    def get_current_arm_positions(self):
        active_names = list(
            self.group.get_active_joints()
        )

        values = list(
            self.group.get_current_joint_values()
        )

        lookup = dict(
            zip(active_names, values)
        )

        missing = [
            name
            for name in ROBOT_JOINT_NAMES
            if name not in lookup
        ]

        if missing:
            fail(
                "MoveGroup current state missing "
                "joints: {}".format(missing)
            )

        return [
            float(lookup[name])
            for name in ROBOT_JOINT_NAMES
        ]

    def check_current_vs_target(
        self,
        target,
        tolerance,
        label,
    ):
        current = (
            self.get_current_arm_positions()
        )

        result = max_joint_difference(
            current,
            target,
        )

        print(
            "{} max difference: {:.9f} rad "
            "({})".format(
                label,
                result["max_difference"],
                result["joint_name"],
            )
        )

        for i in range(6):
            print(
                "    {} current={:.9f} "
                "target={:.9f} diff={:.9f}".format(
                    ROBOT_JOINT_NAMES[i],
                    current[i],
                    target[i],
                    result["differences"][i],
                )
            )

        if (
            result["max_difference"]
            > tolerance
        ):
            fail(
                "{} exceeds tolerance: "
                "{:.9f} > {:.9f} rad".format(
                    label,
                    result["max_difference"],
                    tolerance,
                )
            )

    def execute_arm(self, action):
        index = action["action_index"]

        print()
        print(
            "[{}] ARM_MOTION START".format(
                index
            )
        )

        self.check_current_vs_target(
            action["start_positions"],
            self.start_tolerance_rad,
            "ARM {} start".format(index),
        )

        result = self.group.execute(
            action["robot_trajectory"],
            wait=True,
        )

        self.group.stop()

        if not result:
            fail(
                "ARM_MOTION {} execute() "
                "returned failure".format(index)
            )

        self.check_current_vs_target(
            action["end_positions"],
            self.end_tolerance_rad,
            "ARM {} end".format(index),
        )

        print(
            "[{}] ARM_MOTION COMPLETE".format(
                index
            )
        )

    def execute_gripper(self, action):
        index = action["action_index"]

        print()
        print(
            "[{}] GRIPPER_EVENT START".format(
                index
            )
        )

        print(
            "    from_m = {:.6f}".format(
                action["from_m"]
            )
        )

        print(
            "    to_m   = {:.6f}".format(
                action["to_m"]
            )
        )

        goal = GripperCommandGoal()

        goal.command.position = float(
            action["to_m"]
        )

        goal.command.max_effort = float(
            self.gripper_effort
        )

        self.gripper_client.send_goal(goal)

        finished = (
            self.gripper_client.wait_for_result(
                rospy.Duration(
                    self.gripper_timeout_sec
                )
            )
        )

        if not finished:
            self.gripper_client.cancel_goal()
            fail(
                "GRIPPER_EVENT {} timed out".format(
                    index
                )
            )

        state = self.gripper_client.get_state()
        result = self.gripper_client.get_result()

        print(
            "    action state:",
            state,
        )
        print(
            "    result:",
            result,
        )

        if state != GoalStatus.SUCCEEDED:
            fail(
                "GRIPPER_EVENT {} failed; "
                "GoalStatus={}".format(
                    index,
                    state,
                )
            )

        print(
            "[{}] GRIPPER_EVENT COMPLETE".format(
                index
            )
        )

    def execute_wait(self, action):
        print()
        print(
            "[{}] WAIT {:.3f}s".format(
                action["action_index"],
                action["duration_sec"],
            )
        )

        rospy.sleep(
            action["duration_sec"]
        )

    def execute_sync(self, action):
        print()
        print(
            "[{}] SYNC_EVENT waiting on {}".format(
                action["action_index"],
                action["topic"],
            )
        )

        deadline = (
            rospy.Time.now()
            + rospy.Duration(
                action["timeout_sec"]
            )
        )

        while not rospy.is_shutdown():

            remaining = (
                deadline - rospy.Time.now()
            ).to_sec()

            if remaining <= 0.0:
                fail(
                    "SYNC_EVENT {} timed out".format(
                        action["action_index"]
                    )
                )

            try:
                msg = rospy.wait_for_message(
                    action["topic"],
                    Bool,
                    timeout=min(
                        remaining,
                        1.0,
                    ),
                )
            except rospy.ROSException:
                continue

            if (
                bool(msg.data)
                == action["expected_value"]
            ):
                print(
                    "[{}] SYNC_EVENT COMPLETE".format(
                        action["action_index"]
                    )
                )
                return

    def preflight_runtime_checks(self):
        print()
        print(
            "===== RUNTIME PREFLIGHT ====="
        )

        first_arm = None

        for action in self.prepared_actions:
            if action["type"] == "ARM_MOTION":
                first_arm = action
                break

        if first_arm is None:
            fail(
                "Sequence has no ARM_MOTION"
            )

        self.check_current_vs_target(
            first_arm["start_positions"],
            self.start_tolerance_rad,
            "Sequence initial state",
        )

        print(
            "Waiting for gripper action server..."
        )

        if not self.gripper_client.wait_for_server(
            rospy.Duration(5.0)
        ):
            fail(
                "Gripper action server unavailable: "
                + GRIPPER_ACTION
            )

        print(
            "Gripper action server: OK"
        )
        print(
            "Runtime preflight: OK"
        )

    def run(self):
        self.prepare_all_actions()
        self.preflight_runtime_checks()

        if not self.execute_enabled:
            print()
            print(
                "===== DRY-RUN COMPLETE ====="
            )
            print(
                "No robot command was sent."
            )
            return

        print()
        print(
            "WARNING: THIS WILL EXECUTE THE COMPLETE "
            "COBOTTA SEQUENCE."
        )
        print(
            "Actions will run continuously without "
            "manual confirmation between actions."
        )
        print(
            "Type exactly:"
        )
        print(
            "EXECUTE COBOTTA COMPLETE SEQUENCE"
        )

        try:
            answer = raw_input("> ")
        except NameError:
            answer = input("> ")

        if (
            answer
            != "EXECUTE COBOTTA COMPLETE SEQUENCE"
        ):
            fail(
                "Execution cancelled: confirmation "
                "text did not match."
            )

        print()
        print(
            "===== SEQUENCE EXECUTION START ====="
        )

        for action in self.prepared_actions:

            if rospy.is_shutdown():
                fail(
                    "ROS shutdown requested"
                )

            action_type = action["type"]

            if action_type == "ARM_MOTION":
                self.execute_arm(action)

            elif action_type == "GRIPPER_EVENT":
                self.execute_gripper(action)

            elif action_type == "WAIT":
                self.execute_wait(action)

            elif action_type == "SYNC_EVENT":
                self.execute_sync(action)

        print()
        print(
            "===== COMPLETE SEQUENCE SUCCESS ====="
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        help="generic_sequence_timed.json",
    )

    parser.add_argument(
        "--trajectory-dir",
        default=None,
        help=(
            "Directory containing the timed ARM "
            "trajectory YAML files"
        ),
    )

    parser.add_argument(
        "--start-tolerance-rad",
        type=float,
        default=DEFAULT_START_TOLERANCE_RAD,
    )

    parser.add_argument(
        "--end-tolerance-rad",
        type=float,
        default=DEFAULT_END_TOLERANCE_RAD,
    )

    parser.add_argument(
        "--gripper-effort",
        type=float,
        default=DEFAULT_GRIPPER_EFFORT,
    )

    parser.add_argument(
        "--gripper-timeout-sec",
        type=float,
        default=DEFAULT_GRIPPER_TIMEOUT_SEC,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Actually execute the sequence. "
            "Without this option only dry-run "
            "validation is performed."
        ),
    )

    args = parser.parse_args(
        rospy.myargv()[1:]
    )

    rospy.init_node(
        "cobotta_generic_real_sequence_executor"
    )

    executor = RealSequenceExecutor(
        input_file=args.input,
        trajectory_dir=args.trajectory_dir,
        start_tolerance_rad=
            args.start_tolerance_rad,
        end_tolerance_rad=
            args.end_tolerance_rad,
        gripper_effort=
            args.gripper_effort,
        gripper_timeout_sec=
            args.gripper_timeout_sec,
        execute=args.execute,
    )

    executor.run()


if __name__ == "__main__":
    exit_code = 0

    try:
        main()

    except Exception as exc:
        print()
        print(
            "===== SEQUENCE ABORTED ====="
        )
        print(
            "ERROR:",
            str(exc),
        )
        exit_code = 1

    finally:
        try:
            moveit_commander.roscpp_shutdown()
        except Exception:
            pass

    sys.exit(exit_code)
