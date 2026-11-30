"""Launch AI Person Detector (YOLO11n-pose + OSNet Re-ID), Click-to-Lock GUI & Mecanum Follower."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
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

    node_person_tracker = Node(
        package='mecanum_description',
        executable='astra_person_tracker.py',
        name='astra_person_tracker',
        output='screen',
        parameters=[{
            'camera_mode': camera_mode,
            'use_compressed': use_compressed,
            'show_gui': show_gui,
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
        }],
        condition=IfCondition(enable_follower),
    )

    return LaunchDescription([
        declare_camera_mode,
        declare_use_compressed,
        declare_show_gui,
        declare_enable_follower,
        declare_target_dist,
        declare_fps,
        astra_camera_launch,
        node_person_tracker,
        node_person_follower,
    ])
