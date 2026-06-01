from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_control_interfaces.msg import (
    MotionUpdate,
    TrajectoryGenerationMode,
)
from ament_index_python.packages import get_package_share_directory
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Point, Pose, Quaternion
from rclpy.duration import Duration
from scipy.spatial.transform import Rotation as R
import torch
import os
import numpy as np
import cv2
from ultralytics import YOLO
import time
import rclpy
import tf2_ros

#from rclpy.node import Node

def quaternion_matrix(q):
    """
    Convert quaternion [x, y, z, w] into a 4x4 homogeneous rotation matrix.
    """
    x, y, z, w = q

    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    return np.array([
        [1 - 2*(yy + zz),     2*(xy - wz),     2*(xz + wy), 0.0],
        [2*(xy + wz),         1 - 2*(xx + zz), 2*(yz - wx), 0.0],
        [2*(xz - wy),         2*(yz + wx),     1 - 2*(xx + yy), 0.0],
        [0.0,                 0.0,             0.0,           1.0]
    ], dtype=np.float64)

class WaveArm(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.get_logger().info("WaveArm.__init__()")

        self.model = YOLO("/home/ali/Desktop/Projects/ws_aic/src/aic/runs/detect/YOLO_model-3/weights/best.pt")   

        cv2.startWindowThread()
        self.last_save_time = 0.0

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, parent_node)

    # ----------------------------
    # TF: world -> camera
    # ----------------------------
    def get_camera_pose(self, target_frame, source_frame):
        
        try:
        
            transform = self.tf_buffer.lookup_transform(target_frame, source_frame, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=0.2))

            t = transform.transform.translation
            q = transform.transform.rotation

            R_bc = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            t_bc = np.array([t.x, t.y, t.z]).reshape(3, 1)

            # invert to get world -> camera
            R_cb = R_bc.T
            t_cb = -R_cb @ t_bc

            self.get_logger().info("TF AQUASITION SUCCESS")
            
            return R_cb, t_cb
    
        except Exception as e:
            self.get_logger().error(f"TF ERROR: {e}")
            return None, None
        
    # ----------------------------
    # Detection
    # ----------------------------
     
    def detect_socket(self, results):
        if results is None or results.boxes is None:
            return None

        xywh = results.boxes.xywh

        if xywh is None:
            return None

        xywh = xywh.detach().cpu().numpy()

        if xywh.size == 0:
            return None

        cx, cy = xywh[0][:2]
        return np.array([cx, cy])

    def detect_tip(self, results):
        res = results[0]
        if res.keypoints is None or res.keypoints.xy is None:
            return None

        kpts = res.keypoints.xy
        if len(kpts) == 0:
            return None

        return kpts[0][0].detach().cpu().numpy()
    
    # ----------------------------
    # Camera intrinsics
    # ----------------------------

    def get_K(self, camera_info):
        return np.array(camera_info.k).reshape(3, 3)

    # ----------------------------
    # Triangulation (safe)
    # ----------------------------
    
    def triangulate(self, P1, P2, pt1, pt2):

        if pt1 is None or pt2 is None:
            return None
    
        pts1 = np.array(pt1, dtype=np.float32).reshape(1, 1, 2)
        pts2 = np.array(pt2, dtype=np.float32).reshape(1, 1, 2)

        X_h = cv2.triangulatePoints(P1, P2, pts1, pts2)

        if X_h is None:
            return None

        if abs(X_h[3]) < 1e-6:
            return None

        X = X_h[:3] / X_h[3]
        return X.flatten()

    # ----------------------------
    # Main task
    # ----------------------------
    def insert_cable(self, task: Task, get_observation: GetObservationCallback, move_robot: MoveRobotCallback, send_feedback: SendFeedbackCallback,):

        self.get_logger().info(f"WaveArm.insert_cable() enter. Task: {task}")

        start_time = self.time_now()
        timeout = Duration(seconds=30.0)

        send_feedback("waving the arm around")

        def to_img(img, info):
            arr = np.array(img.data, dtype=np.uint8)
            return arr.reshape((info.height, info.width, 3))

        while (self.time_now() - start_time) < timeout:
            self.sleep_for(0.025)

            observation = get_observation()
            if observation is None:
                continue

            # ----------------------------
            # Images
            # ----------------------------

            leftImg = to_img(observation.left_image, observation.left_camera_info)
            centerImg = to_img(observation.center_image, observation.center_camera_info)
            rightImg = to_img(observation.right_image, observation.right_camera_info)

            current_time = time.time()
            ts = int(current_time * 1000)

            if current_time - self.last_save_time > 0.5:  

                cv2.imwrite(f"/home/ali/Desktop/Projects/ws_aic/src/aic/the_team_policy/images/left_image_{ts}.png", leftImg)
                cv2.imwrite(f"/home/ali/Desktop/Projects/ws_aic/src/aic/the_team_policy/images/center_image_{ts}.png", centerImg)
                cv2.imwrite(f"/home/ali/Desktop/Projects/ws_aic/src/aic/the_team_policy/images/right_image_{ts}.png", rightImg)

                self.last_save_time = current_time

            # ----------------------------
            # YOLO (batch inference)
            # ----------------------------

            results = self.model.predict(
                [leftImg, centerImg, rightImg],
                imgsz=640,
                verbose=False
            )

            left_results, center_results, right_results = results

            #cv2.imshow("Pose", center_results.plot())
            #cv2.waitKey(1)

            # ----------------------------
            # detections
            # ----------------------------
            
            left_socket = self.detect_socket(left_results)
            center_socket = self.detect_socket(center_results)
            right_socket = self.detect_socket(right_results)

            # ----------------------------
            # intrinsics
            # ----------------------------

            K_left = self.get_K(observation.left_camera_info)
            K_center = self.get_K(observation.center_camera_info)
            K_right = self.get_K(observation.right_camera_info)

            # ----------------------------
            # TF extrinsics
            # ----------------------------

            R_left, T_left = self.get_camera_pose("base_link", "left_camera/optical")
            R_center, T_center = self.get_camera_pose("base_link", "center_camera/optical")
            R_right, T_right = self.get_camera_pose("base_link", "right_camera/optical")

            # ----------------------------
            # projection matrices
            # ----------------------------
            
            P_left = K_left @ np.hstack((R_left, T_left))
            P_center = K_center @ np.hstack((R_center, T_center))
            P_right = K_right @ np.hstack((R_right, T_right))

            # ----------------------------
            # triangulation
            # ----------------------------
            
            self.get_logger().info("DETECTING")

            X1 = self.triangulate(P_left, P_center, left_socket, center_socket)
            X2 = self.triangulate(P_center, P_right, center_socket, right_socket)
            X3 = self.triangulate(P_left, P_right, left_socket, right_socket)

            points = [p for p in [X1, X2, X3] if p is not None]

            if len(points) == 0:
                self.get_logger().warn("No valid triangulation points")
                continue

            socket_3d = np.mean(np.array(points), axis=0)

            if np.any(np.isnan(socket_3d)):
                self.get_logger().warn("Triangulation produced NaNs")
                continue

            self.get_logger().info(f"3D SOCKET: {socket_3d}")

            x, y, z = socket_3d

            # ----------------------------
           # motion (fixed quaternion)
#            # ----------------------------

            t = (
                observation.center_image.header.stamp.sec
                + observation.center_image.header.stamp.nanosec / 1e9
            )

            # slow non-repeating frequencies
            fx = 0.11
            fy = 0.17
            fz = 0.07

            # workspace center
            cx = -0.40
            cy = 0.45
            cz = 0.28

            # amplitudes
            ax = 0.10
            ay = 0.22
            az = 0.08

            # smooth training trajectory
            x = cx + ax * np.sin(2 * np.pi * fx * t)
            y = cy + ay * np.sin(2 * np.pi * fy * t + np.pi / 2)
            z = cz + az * np.sin(2 * np.pi * fz * t + np.pi / 4)

            self.set_pose_target(
                move_robot=move_robot,
                pose=Pose(
                    position=Point(
                        x=float(x),
                        y=float(y),
                        z=float(z),
                    ),
                    orientation=Quaternion(
                        x=1.0,
                        y=0.0,
                        z=0.0,
                        w=0.0,
                    ),
                ),
            )

        self.get_logger().info("WaveArm.insert_cable() exiting...")
        cv2.destroyAllWindows()
        return True