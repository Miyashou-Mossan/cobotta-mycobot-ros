#!/usr/bin/env python3

import copy
import hashlib
import io
import re
import sys
import threading
from pathlib import Path

import rospy
import moveit_commander

from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import (
    CollisionObject,
    PlanningScene,
    PlanningSceneComponents,
)
from moveit_msgs.srv import (
    ApplyPlanningScene,
    ApplyPlanningSceneRequest,
    GetPlanningScene,
    GetPlanningSceneRequest,
)
from origami_stand_manager.srv import (
    SetOrigamiStand,
    SetOrigamiStandResponse,
)


STAND_DIR = Path.home() / "origami_stands"
SERVICE_NAME = "/origami_stand_manager/set_stand"

REQUIRED_OBJECTS = {
    "ground",
    "cobotta_mount",
    "mycobot_mount",
    "paper_stand",
}


def serialize_message(message):
    buffer = io.BytesIO()
    message.serialize(buffer)
    return buffer.getvalue()


def same_geometry(a, b):
    return (
        a.id == b.id
        and a.header.frame_id == b.header.frame_id
        and a.pose == b.pose
        and len(a.meshes) == len(b.meshes)
        and all(
            serialize_message(x) == serialize_message(y)
            for x, y in zip(a.meshes, b.meshes)
        )
    )


class OrigamiStandService:

    def __init__(self):
        self.lock = threading.Lock()

        self.scene = moveit_commander.PlanningSceneInterface(
            synchronous=True
        )

        rospy.wait_for_service(
            "/get_planning_scene",
            timeout=10.0
        )

        rospy.wait_for_service(
            "/apply_planning_scene",
            timeout=10.0
        )

        self.get_scene = rospy.ServiceProxy(
            "/get_planning_scene",
            GetPlanningScene
        )

        self.apply_scene = rospy.ServiceProxy(
            "/apply_planning_scene",
            ApplyPlanningScene
        )

        self.service = rospy.Service(
            SERVICE_NAME,
            SetOrigamiStand,
            self.handle_request
        )

        rospy.loginfo(
            "Origami Stand Service ready: %s",
            SERVICE_NAME
        )

    def get_objects(self):
        request = GetPlanningSceneRequest()
        request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        )

        response = self.get_scene(request)

        return {
            obj.id: obj
            for obj in response.scene.world.collision_objects
        }

    def apply_object(self, collision_object):
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True

        scene.world.collision_objects.append(
            collision_object
        )

        request = ApplyPlanningSceneRequest()
        request.scene = scene

        response = self.apply_scene(request)

        return response.success

    def response(self, success, name="", sha256="", message=""):
        return SetOrigamiStandResponse(
            success=success,
            applied_stand=name,
            applied_sha256=sha256,
            message=message
        )

    def handle_request(self, request):
        with self.lock:
            return self.process_request(request)

    def process_request(self, request):
        name = request.stand_name
        expected_sha = request.sha256.lower()

        # 指定フォルダ内のSTLのみ許可
        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+\.stl",
            name,
            flags=re.IGNORECASE
        ):
            return self.response(
                False,
                message="Invalid STL filename"
            )

        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            return self.response(
                False,
                message="Invalid SHA256"
            )

        stl_path = STAND_DIR / name

        if not stl_path.is_file():
            return self.response(
                False,
                message="STL file not found"
            )

        # シンボリックリンク等によるディレクトリ外参照を拒否
        if stl_path.resolve().parent != STAND_DIR.resolve():
            return self.response(
                False,
                message="STL path outside allowed directory"
            )

        actual_sha = hashlib.sha256(
            stl_path.read_bytes()
        ).hexdigest()

        if actual_sha != expected_sha:
            return self.response(
                False,
                message="STL SHA256 mismatch"
            )

        try:
            before = self.get_objects()

            if set(before) != REQUIRED_OBJECTS:
                return self.response(
                    False,
                    message="Unexpected Planning Scene objects"
                )

            old_stand = copy.deepcopy(
                before["paper_stand"]
            )

            pose = PoseStamped()
            pose.header.frame_id = old_stand.header.frame_id
            pose.pose = old_stand.pose

            new_stand = self.scene.make_mesh(
                "paper_stand",
                pose,
                str(stl_path),
                scale=(0.001, 0.001, 0.001)
            )

            if new_stand.operation != CollisionObject.ADD:
                raise RuntimeError(
                    "Unexpected collision operation"
                )

            if len(new_stand.meshes) != 1:
                raise RuntimeError(
                    "Unexpected STL mesh count"
                )

            if not self.apply_object(new_stand):
                raise RuntimeError(
                    "Planning Scene update rejected"
                )

            after = self.get_objects()

            if set(after) != REQUIRED_OBJECTS:
                raise RuntimeError(
                    "Collision object IDs changed"
                )

            for obj_name in REQUIRED_OBJECTS - {"paper_stand"}:
                if (
                    serialize_message(after[obj_name])
                    != serialize_message(before[obj_name])
                ):
                    raise RuntimeError(
                        "Other collision object changed: "
                        + obj_name
                    )

            if not same_geometry(
                after["paper_stand"],
                new_stand
            ):
                raise RuntimeError(
                    "Updated paper stand mismatch"
                )

            return self.response(
                True,
                name=name,
                sha256=actual_sha,
                message="Paper stand updated and verified"
            )

        except Exception as error:
            rospy.logerr(
                "Stand update failed: %s",
                error
            )

            # 更新前状態を取得できている場合のみ復元
            if "old_stand" in locals():
                try:
                    restore = copy.deepcopy(old_stand)
                    restore.operation = CollisionObject.ADD

                    if not self.apply_object(restore):
                        raise RuntimeError(
                            "Restore request rejected"
                        )

                    restored = self.get_objects()

                    if not same_geometry(
                        restored["paper_stand"],
                        old_stand
                    ):
                        raise RuntimeError(
                            "Restore verification failed"
                        )

                    return self.response(
                        False,
                        message=(
                            "Update failed; previous stand restored: "
                            + str(error)
                        )
                    )

                except Exception as restore_error:
                    rospy.logerr(
                        "RESTORE FAILED: %s",
                        restore_error
                    )

                    return self.response(
                        False,
                        message=(
                            "CRITICAL: Update and restore failed. "
                            "Do not execute robot motion. "
                            + str(restore_error)
                        )
                    )

            return self.response(
                False,
                message="Update failed: " + str(error)
            )


def main():
    moveit_commander.roscpp_initialize(sys.argv)

    rospy.init_node(
        "origami_stand_service",
        anonymous=False
    )

    OrigamiStandService()
    rospy.spin()


if __name__ == "__main__":
    main()
