#!/usr/bin/env python3
import argparse
import json
import re
import sys


SERVICE_NAME = "/origami_stand_manager/set_stand"


def output(success, stand="", sha256="", message=""):
    print(json.dumps({
        "success": success,
        "applied_stand": stand,
        "applied_sha256": sha256,
        "message": message
    }, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stand", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+\.stl",
        args.stand,
        flags=re.IGNORECASE
    ):
        output(False, message="Invalid STL filename")
        return 1

    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        output(False, message="Invalid SHA256 format")
        return 1

    if args.timeout <= 0:
        output(False, message="Invalid timeout")
        return 1

    try:
        import rospy
        from origami_stand_manager.srv import SetOrigamiStand

        rospy.init_node(
            "origami_stand_client",
            anonymous=True,
            disable_signals=True
        )

        rospy.wait_for_service(
            SERVICE_NAME,
            timeout=args.timeout
        )

        service = rospy.ServiceProxy(
            SERVICE_NAME,
            SetOrigamiStand
        )

        response = service(
            args.stand,
            args.sha256.lower()
        )

        output(
            response.success,
            response.applied_stand,
            response.applied_sha256,
            response.message
        )

        return 0 if response.success else 1

    except Exception as exc:
        output(False, message="ROS communication failed: " + str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
