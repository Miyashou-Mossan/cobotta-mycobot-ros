#!/usr/bin/env python3
"""Read-only health check for the origami robot ROS environment."""

import argparse
import math
import queue
import socket
import sys
import threading
import xml.etree.ElementTree as ET

import rosgraph
import rospy
import tf2_ros
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene, GetPlanningSceneRequest


EXPECTED_CONTROLLER = (
    "moveit_fake_controller_manager/MoveItFakeControllerManager"
)
REQUIRED_SERVICES = {
    "/compute_ik",
    "/compute_fk",
    "/check_state_validity",
    "/get_planning_scene",
}
REQUIRED_GROUPS = {"cobotta_arm", "mycobot_arm", "dual_arm"}
REQUIRED_COLLISION_OBJECTS = {
    "ground",
    "cobotta_mount",
    "mycobot_mount",
    "paper_stand",
}
EXPECTED_TRANSLATION = (0.260, -0.070, 0.107)
EXPECTED_RPY = (0.0, 0.0, math.pi / 4.0)
DEFAULT_TIMEOUT_SEC = 3.0
DEFAULT_TCP_PORT = 10000
DEFAULT_TRANSLATION_TOLERANCE_M = 0.0001
DEFAULT_ANGLE_TOLERANCE_RAD = 0.001
TCP_STATE_NOTE = (
    "socket counts may include both endpoints of one same-host connection; "
    "port state does not identify the peer or guarantee Unity communication"
)


class DiagnosticReport:
    def __init__(self):
        self.required_results = []

    def required(self, label, passed, detail):
        self.required_results.append(bool(passed))
        print("{} {}: {}".format("PASS" if passed else "FAIL", label, detail))

    @staticmethod
    def info(label, detail):
        print("INFO {}: {}".format(label, detail))

    def passed(self):
        return bool(self.required_results) and all(self.required_results)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description="Read-only diagnostic for the origami robot ROS environment."
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="timeout for each ROS operation in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--tcp-port",
        type=int,
        default=None,
        help=(
            "TCP port to inspect; if omitted, use the Endpoint parameter when "
            "available, otherwise {}".format(DEFAULT_TCP_PORT)
        ),
    )
    parser.add_argument(
        "--translation-tolerance",
        type=float,
        default=DEFAULT_TRANSLATION_TOLERANCE_M,
        help="TF translation tolerance in metres (default: %(default)g)",
    )
    parser.add_argument(
        "--angle-tolerance",
        type=float,
        default=DEFAULT_ANGLE_TOLERANCE_RAD,
        help="TF roll/pitch/yaw tolerance in radians (default: %(default)g)",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        parser.error("--timeout must be finite and greater than zero")
    if args.tcp_port is not None and not 1 <= args.tcp_port <= 65535:
        parser.error("--tcp-port must be in the range 1..65535")
    if (
        not math.isfinite(args.translation_tolerance)
        or args.translation_tolerance < 0.0
    ):
        parser.error("--translation-tolerance must be finite and not negative")
    if not math.isfinite(args.angle_tolerance) or args.angle_tolerance < 0.0:
        parser.error("--angle-tolerance must be finite and not negative")
    return args


def call_with_timeout(function, timeout):
    """Run a potentially blocking service call with a process-local timeout."""
    result_queue = queue.Queue(maxsize=1)

    def worker():
        try:
            result_queue.put((True, function()))
        except Exception as error:  # ROS transport exceptions vary by package.
            result_queue.put((False, error))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        succeeded, value = result_queue.get(timeout=timeout)
    except queue.Empty as error:
        raise TimeoutError("operation exceeded {:.3f} s".format(timeout)) from error
    if not succeeded:
        raise value
    return value


def master_state(master):
    publishers, subscribers, services = master.getSystemState()
    nodes = set()
    for _name, providers in publishers + subscribers + services:
        nodes.update(providers)
    service_names = {name for name, _providers in services}
    return nodes, service_names


def semantic_group_names(xml_text):
    root = ET.fromstring(xml_text)
    names = set()
    for element in root:
        if element.tag.rsplit("}", 1)[-1] == "group" and element.get("name"):
            names.add(element.get("name"))
    return names


def is_endpoint_node(node_name):
    base_name = node_name.rsplit("/", 1)[-1]
    return base_name == "unity_endpoint" or base_name.startswith("unity_endpoint_")


def quaternion_to_rpy(quaternion):
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    roll = math.atan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y),
    )
    pitch_term = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, pitch_term)))
    yaw = math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    return roll, pitch, yaw


def angular_error(actual, expected):
    return abs(math.atan2(math.sin(actual - expected), math.cos(actual - expected)))


def read_tcp_states(port):
    listen_count = 0
    established_count = 0
    readable_tables = 0
    errors = []
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, encoding="ascii") as stream:
                lines = stream.readlines()[1:]
            readable_tables += 1
        except OSError as error:
            errors.append("{}: {}".format(path, error))
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 4:
                continue
            try:
                local_port = int(fields[1].rsplit(":", 1)[1], 16)
                remote_port = int(fields[2].rsplit(":", 1)[1], 16)
            except (IndexError, ValueError):
                continue
            state = fields[3]
            if state == "0A" and local_port == port:
                listen_count += 1
            elif state == "01" and port in (local_port, remote_port):
                established_count += 1
    if not readable_tables:
        raise OSError("; ".join(errors) or "TCP state tables are unavailable")
    return listen_count, established_count


def get_endpoint_port(endpoint_nodes, requested_port):
    if requested_port is not None:
        return requested_port, "command line"
    for node in sorted(endpoint_nodes):
        parameter = node.rstrip("/") + "/tcp_port"
        try:
            if rospy.has_param(parameter):
                value = int(rospy.get_param(parameter))
                if 1 <= value <= 65535:
                    return value, parameter
        except (TypeError, ValueError, rospy.ROSException):
            pass
    return DEFAULT_TCP_PORT, "default"


def report_master_unavailable(report, reason, tcp_port):
    report.required("ROS Master", False, reason)
    for label in (
        "Controller",
        "MoveIt Services",
        "Planning Groups",
        "TF world -> paper_center",
        "Collision Objects",
    ):
        report.required(label, False, "not checked because ROS Master is unavailable")
    report.info("RViz", "not checked because ROS Master is unavailable")
    report.info("Endpoint", "not checked because ROS Master is unavailable")
    try:
        listeners, connections = read_tcp_states(tcp_port)
        report.info("TCP LISTEN", "port {}: {} socket(s)".format(tcp_port, listeners))
        report.info(
            "TCP ESTABLISHED",
            "port {}: {} socket(s)".format(tcp_port, connections),
        )
        report.info("TCP interpretation", TCP_STATE_NOTE)
    except OSError as error:
        report.info("TCP", "unavailable: {}".format(error))


def run_diagnostic(args):
    report = DiagnosticReport()
    socket.setdefaulttimeout(args.timeout)
    master = rosgraph.Master("/check_origami_environment")
    try:
        master_pid = master.getPid()
    except Exception as error:
        report_master_unavailable(
            report,
            "connection failed within {:.3f} s: {}".format(args.timeout, error),
            args.tcp_port or DEFAULT_TCP_PORT,
        )
        return report

    report.required("ROS Master", True, "connected (PID {})".format(master_pid))
    try:
        rospy.init_node(
            "check_origami_environment",
            anonymous=True,
            disable_signals=True,
        )
        nodes, service_names = master_state(master)
    except Exception as error:
        for label in (
            "Controller",
            "MoveIt Services",
            "Planning Groups",
            "TF world -> paper_center",
            "Collision Objects",
        ):
            report.required(label, False, "ROS state unavailable: {}".format(error))
        return report

    controller_parameter = "/move_group/moveit_controller_manager"
    try:
        controller = rospy.get_param(controller_parameter)
        report.required(
            "Controller",
            controller == EXPECTED_CONTROLLER,
            "{}={!r}; expected {!r}".format(
                controller_parameter, controller, EXPECTED_CONTROLLER
            ),
        )
    except Exception as error:
        report.required(
            "Controller",
            False,
            "cannot read {}: {}".format(controller_parameter, error),
        )

    missing_services = sorted(REQUIRED_SERVICES - service_names)
    report.required(
        "MoveIt Services",
        not missing_services,
        (
            "all required services exist (presence only; no IK/FK/validity calls)"
            if not missing_services
            else "missing: {}".format(", ".join(missing_services))
        ),
    )

    semantic_parameter = "/robot_description_semantic"
    try:
        groups = semantic_group_names(rospy.get_param(semantic_parameter))
        missing_groups = sorted(REQUIRED_GROUPS - groups)
        extra_groups = sorted(groups - REQUIRED_GROUPS)
        report.required(
            "Planning Groups",
            not missing_groups,
            (
                "required groups present; additional={}".format(extra_groups)
                if not missing_groups
                else "missing={}; detected={}".format(missing_groups, sorted(groups))
            ),
        )
    except Exception as error:
        report.required(
            "Planning Groups",
            False,
            "cannot parse {} as XML: {}".format(semantic_parameter, error),
        )

    tf_buffer = tf2_ros.Buffer()
    tf_listener = tf2_ros.TransformListener(tf_buffer)
    try:
        transform = tf_buffer.lookup_transform(
            "world",
            "paper_center",
            rospy.Time(0),
            rospy.Duration(args.timeout),
        )
        translation = transform.transform.translation
        actual_translation = (translation.x, translation.y, translation.z)
        actual_rpy = quaternion_to_rpy(transform.transform.rotation)
        translation_errors = [
            abs(actual - expected)
            for actual, expected in zip(actual_translation, EXPECTED_TRANSLATION)
        ]
        angle_errors = [
            angular_error(actual, expected)
            for actual, expected in zip(actual_rpy, EXPECTED_RPY)
        ]
        tf_passed = (
            max(translation_errors) <= args.translation_tolerance
            and max(angle_errors) <= args.angle_tolerance
        )
        report.required(
            "TF world -> paper_center",
            tf_passed,
            (
                "translation=({:.6f}, {:.6f}, {:.6f}) m, "
                "RPY=({:.6f}, {:.6f}, {:.6f}) deg; "
                "tolerances: translation={} m, angle={} rad ({:.6f} deg)"
            ).format(
                actual_translation[0],
                actual_translation[1],
                actual_translation[2],
                math.degrees(actual_rpy[0]),
                math.degrees(actual_rpy[1]),
                math.degrees(actual_rpy[2]),
                args.translation_tolerance,
                args.angle_tolerance,
                math.degrees(args.angle_tolerance),
            ),
        )
    except Exception as error:
        report.required(
            "TF world -> paper_center",
            False,
            "lookup failed within {:.3f} s: {}".format(args.timeout, error),
        )
    del tf_listener

    if "/get_planning_scene" not in service_names:
        report.required(
            "Collision Objects",
            False,
            "/get_planning_scene is unavailable; Planning Scene was not queried",
        )
    else:
        try:
            request = GetPlanningSceneRequest()
            request.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
            proxy = rospy.ServiceProxy("/get_planning_scene", GetPlanningScene)
            response = call_with_timeout(lambda: proxy(request), args.timeout)
            object_ids = {
                collision_object.id
                for collision_object in response.scene.world.collision_objects
            }
            missing_objects = sorted(REQUIRED_COLLISION_OBJECTS - object_ids)
            additional_objects = sorted(object_ids - REQUIRED_COLLISION_OBJECTS)
            report.required(
                "Collision Objects",
                not missing_objects,
                (
                    "required objects present; additional={}".format(
                        additional_objects
                    )
                    if not missing_objects
                    else "missing={}; detected={}".format(
                        missing_objects, sorted(object_ids)
                    )
                ),
            )
        except Exception as error:
            report.required(
                "Collision Objects",
                False,
                "read-only query failed within {:.3f} s: {}".format(
                    args.timeout, error
                ),
            )

    rviz_nodes = sorted(node for node in nodes if node.rsplit("/", 1)[-1].startswith("rviz"))
    endpoint_nodes = sorted(
        node for node in nodes if is_endpoint_node(node)
    )
    report.info("RViz", "running: {}".format(rviz_nodes) if rviz_nodes else "not running")
    report.info(
        "Endpoint",
        "running: {}".format(endpoint_nodes) if endpoint_nodes else "not running",
    )

    tcp_port, port_source = get_endpoint_port(endpoint_nodes, args.tcp_port)
    try:
        listeners, connections = read_tcp_states(tcp_port)
        report.info(
            "TCP LISTEN",
            "port {} (source: {}): {} socket(s)".format(
                tcp_port, port_source, listeners
            ),
        )
        report.info(
            "TCP ESTABLISHED",
            "port {}: {} socket(s)".format(tcp_port, connections),
        )
        report.info("TCP interpretation", TCP_STATE_NOTE)
    except OSError as error:
        report.info("TCP", "state unavailable for port {}: {}".format(tcp_port, error))
    return report


def main():
    args = parse_arguments(rospy.myargv(argv=sys.argv)[1:])
    print("Origami robot environment diagnostic (read-only)")
    print("Per-operation timeout: {:.3f} s".format(args.timeout))
    report = run_diagnostic(args)
    if report.passed():
        print("PASS OVERALL: required robot environment checks passed")
        exit_code = 0
    else:
        print("FAIL OVERALL: one or more required robot environment checks failed")
        exit_code = 1
    print(
        "INFO Scope: this result does not validate Unity behavior, paper data, "
        "trajectory safety, or real-robot safety"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
