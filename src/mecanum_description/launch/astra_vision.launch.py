"""Launch Orbbec Astra Pro, 3D Moving-Object Tracker, and 3-DOF Mecanum Follower."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Generate launch description for Astra Pro 3D tracking and Mecanum following."""
    astra_pkg = get_package_share_directory('astra_camera')
    astra_launch_file = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')

    start_camera = LaunchConfiguration('start_camera')
    enable_point_cloud = LaunchConfiguration('enable_point_cloud')
    enable_white = LaunchConfiguration('enable_white')
    target_color = LaunchConfiguration('target_color')
    require_motion = LaunchConfiguration('require_motion')
    enable_follower = LaunchConfiguration('enable_follower')
    target_dist = LaunchConfiguration('target_dist')
    fps = LaunchConfiguration('fps')

    declare_start_camera_cmd = DeclareLaunchArgument(
        'start_camera',
        default_value='true',
        description='Launch astra_pro.launch.xml hardware driver',
    )
    declare_point_cloud_cmd = DeclareLaunchArgument(
        'enable_point_cloud',
        default_value='false',
        description='Publish 3D PointCloud2 (keep false on Pi 5 to save CPU and Wi-Fi)',
    )
    declare_white_cmd = DeclareLaunchArgument(
        'enable_white',
        default_value='true',
        description='Enable white square/rectangle detection',
    )
    declare_target_color_cmd = DeclareLaunchArgument(
        'target_color',
        default_value='ANY',
        description='Color filter: ANY, DO, VANG, XANH_LA, XANH_DUONG, or TRANG',
    )
    declare_require_motion_cmd = DeclareLaunchArgument(
        'require_motion',
        default_value='true',
        description='Lock only onto an object that starts moving (ignores static clutter)',
    )
    declare_follower_cmd = DeclareLaunchArgument(
        'enable_follower',
        default_value='false',
        description='Enable 3-DOF Mecanum /cmd_vel visual-servoing follower',
    )
    declare_target_dist_cmd = DeclareLaunchArgument(
        'target_dist',
        default_value='0.85',
        description='Desired standoff distance (meters) from target object',
    )
    declare_fps_cmd = DeclareLaunchArgument(
        'fps',
        default_value='15',
        description='RGB and Depth frame rate (15 FPS recommended)',
    )

    astra_camera_launch = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(astra_launch_file),
        launch_arguments={
            'depth_registration': 'true',
            'enable_point_cloud': enable_point_cloud,
            'enable_colored_point_cloud': enable_point_cloud,
            'color_fps': fps,
            'depth_fps': fps,
            'enable_ir': 'false',
        }.items(),
        condition=IfCondition(start_camera),
    )

    node_object_detector = Node(
        package='mecanum_description',
        executable='astra_object_detector.py',
        name='astra_object_detector',
        output='screen',
        parameters=[{
            'enable_white': enable_white,
            'target_color': target_color,
            'require_motion_to_lock': require_motion,
        }],
    )

    node_object_follower = Node(
        package='mecanum_description',
        executable='astra_object_follower.py',
        name='astra_object_follower',
        output='screen',
        parameters=[{'target_dist_m': target_dist}],
        condition=IfCondition(enable_follower),
    )

    return LaunchDescription([
        declare_start_camera_cmd,
        declare_point_cloud_cmd,
        declare_white_cmd,
        declare_target_color_cmd,
        declare_require_motion_cmd,
        declare_follower_cmd,
        declare_target_dist_cmd,
        declare_fps_cmd,
        astra_camera_launch,
        node_object_detector,
        node_object_follower,
    ])
