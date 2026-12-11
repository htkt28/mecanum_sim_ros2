"""Launch AI Person Detector (YOLO11n-pose + OSNet Re-ID), Click-to-Lock GUI & Mecanum Follower."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    """Generate launch description for AI Target-Specific Person Following."""
    astra_pkg = get_package_share_directory('astra_camera')
    astra_launch_file = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')

    camera_mode = LaunchConfiguration('camera_mode')
    use_compressed = LaunchConfiguration('use_compressed')
    show_gui = LaunchConfiguration('show_gui')
    enable_follower = LaunchConfiguration('enable_follower')
    target_dist = LaunchConfiguration('target_dist')
    fps = LaunchConfiguration('fps')

    declare_camera_mode = DeclareLaunchArgument(
        'camera_mode',
        default_value='astra',
        description="Camera input source: 'astra' (local Astra Pro), 'remote_astra', or 'webcam'",
    )
    declare_use_compressed = DeclareLaunchArgument(
        'use_compressed',
        default_value='false',
        description='Subscribe to /camera/color/image_raw/compressed (useful over Wi-Fi)',
    )
    declare_show_gui = DeclareLaunchArgument(
        'show_gui',
        default_value='true',
        description='Open interactive OpenCV window for Left-Click person locking',
    )
    declare_enable_follower = DeclareLaunchArgument(
        'enable_follower',
        default_value='false',
        description='Enable 3-DOF Mecanum /cmd_vel follower + 360-deg LiDAR collision shield',
    )
    declare_target_dist = DeclareLaunchArgument(
        'target_dist',
        default_value='1.15',
        description='Desired following standoff distance (meters) from locked person',
    )
    declare_fps = DeclareLaunchArgument(
        'fps',
        default_value='15',
        description='Astra Pro RGB and Depth frame rate',
    )
    declare_camera_mount = DeclareLaunchArgument(
        'camera_mount',
        default_value='rear_boom',
        description="Camera mount: 'rear_boom' (23.5cm boom inverted), 'rear_mast', 'under_shelf'",
    )
    declare_cam_pitch = DeclareLaunchArgument(
        'cam_pitch_deg',
        default_value='auto',
        description="Camera pitch deg ('auto': 30.0 rear_boom, 0.0 rear_mast, 2.0 under_shelf)",
    )
    declare_flip_180 = DeclareLaunchArgument(
        'flip_camera_180',
        default_value='auto',
        description="Rotate 180 deg ('auto': true rear_boom/under_shelf, false rear_mast)",
    )

    start_local_astra = PythonExpression(["'", camera_mode, "' == 'astra'"])

    astra_camera_launch = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(astra_launch_file),
        launch_arguments={
            'depth_registration': 'true',
            'enable_point_cloud': 'false',
            'enable_colored_point_cloud': 'false',
            'color_fps': fps,
            'depth_fps': fps,
            'enable_ir': 'false',
        }.items(),
        condition=IfCondition(start_local_astra),
    )

    def _build_nodes(context, *_a, **_k):
        mount_val = LaunchConfiguration('camera_mount').perform(context).strip().lower()
        is_under = mount_val in ('under_shelf', 'under', 'legacy')
        is_boom = mount_val not in ('under_shelf', 'under', 'legacy', 'rear_mast')
        raw_flip = LaunchConfiguration('flip_camera_180').perform(context).strip().lower()
        resolved_flip = (
            (is_under or is_boom)
            if raw_flip in ('', 'auto')
            else (raw_flip in ('true', '1', 'yes'))
        )
        raw_pitch = LaunchConfiguration('cam_pitch_deg').perform(context).strip().lower()
        def_pitch = 2.0 if is_under else (30.0 if is_boom else 0.0)
        cam_pitch = def_pitch if raw_pitch in ('', 'auto') else float(raw_pitch)
        p_rad = math.radians(cam_pitch)
        if is_under:
            cam_x = 0.240
            cam_y = 0.036 if resolved_flip else -0.036
        elif is_boom:
            cam_x = round(
                0.085 - 0.020 * math.cos(p_rad) - 0.015 * math.sin(p_rad)
                + 0.01712 * math.cos(p_rad),
                3,
            )
            cam_y = -0.0125 if resolved_flip else 0.0125
        else:
            cam_x = round(
                -0.110 - 0.020 * math.cos(p_rad) + 0.015 * math.sin(p_rad)
                + 0.01712 * math.cos(p_rad),
                3,
            )
            cam_y = -0.0125 if resolved_flip else 0.0125

        node_person_tracker = Node(
            package='mecanum_description',
            executable='astra_person_tracker.py',
            name='astra_person_tracker',
            output='screen',
            parameters=[{
                'camera_mode': camera_mode,
                'use_compressed': use_compressed,
                'show_gui': show_gui,
                'flip_camera_180': resolved_flip,
            }],
        )
        node_person_follower = Node(
            package='mecanum_description',
            executable='astra_object_follower.py',
            name='astra_person_follower',
            output='screen',
            parameters=[{
                'target_dist_m': target_dist,
                'max_vx': 0.35,
                'max_vy': 0.25,
                'max_wz': 0.90,
                'cam_x_offset_m': cam_x,
                'cam_y_offset_m': cam_y,
                'cam_pitch_deg': cam_pitch,
            }],
            condition=IfCondition(enable_follower),
        )
        return [node_person_tracker, node_person_follower]

    return LaunchDescription([
        declare_camera_mode,
        declare_use_compressed,
        declare_show_gui,
        declare_enable_follower,
        declare_target_dist,
        declare_fps,
        declare_camera_mount,
        declare_cam_pitch,
        declare_flip_180,
        astra_camera_launch,
        OpaqueFunction(function=_build_nodes),
    ])
