"""Launch Option 2: Custom YOLO11n Object Tracker + 3-DOF DWB / Nav2-DWB Mecanum Follower."""

import math
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import (
    AnyLaunchDescriptionSource,
    PythonLaunchDescriptionSource,
)
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fastdds_unicast import setup_fastdds_wifi_unicast  # noqa: E402, I100


def generate_launch_description():
    """Generate launch description for Option 2 Custom YOLO Object Following with DWB."""
    pkg_path = get_package_share_directory('mecanum_description')
    default_dwb_params = os.path.join(pkg_path, 'config', 'nav2_params_dwb.yaml')
    default_map = os.path.join(pkg_path, 'maps', 'my_gazebo_map.yaml')
    nav_launch_file = os.path.join(pkg_path, 'launch', 'navigation.launch.py')

    try:
        astra_pkg = get_package_share_directory('astra_camera')
        astra_launch_file = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')
        has_astra_pkg = True
    except Exception:
        astra_launch_file = ''
        has_astra_pkg = False

    camera_mode = LaunchConfiguration('camera_mode')
    use_compressed = LaunchConfiguration('use_compressed')
    show_gui = LaunchConfiguration('show_gui')
    model_path = LaunchConfiguration('model_path')
    classes_path = LaunchConfiguration('classes_path')
    target_class = LaunchConfiguration('target_class')
    target_color = LaunchConfiguration('target_color')
    auto_lock_moving = LaunchConfiguration('auto_lock_moving')
    enable_follower = LaunchConfiguration('enable_follower')
    controller_mode = LaunchConfiguration('controller_mode')
    launch_nav2_dwb = LaunchConfiguration('launch_nav2_dwb')
    nav2_params_file = LaunchConfiguration('nav2_params_file')
    nav2_global_frame = LaunchConfiguration('nav2_global_frame')
    use_sim_time = LaunchConfiguration('use_sim_time')
    slam = LaunchConfiguration('slam')
    map_yaml = LaunchConfiguration('map')
    rviz = LaunchConfiguration('rviz')
    target_dist = LaunchConfiguration('target_dist')
    max_detect_dist = LaunchConfiguration('max_detect_dist')
    fallback_box_diag_m = LaunchConfiguration('fallback_box_diag_m')
    flip_camera_180 = LaunchConfiguration('flip_camera_180')
    fps = LaunchConfiguration('fps')

    declare_args = [
        DeclareLaunchArgument(
            'camera_mode',
            default_value='astra',
            description="Camera source: 'astra', 'remote_astra', or 'webcam'",
        ),
        DeclareLaunchArgument(
            'use_compressed',
            default_value='false',
            description='Use /camera/color/image_raw/compressed over Wi-Fi',
        ),
        DeclareLaunchArgument(
            'show_gui',
            default_value='true',
            description='Show interactive OpenCV window (Click: Lock | M: AutoMotion | F: Color)',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value='',
            description='Optional path to custom_objects.onnx (auto-detected in models/ if empty)',
        ),
        DeclareLaunchArgument(
            'classes_path',
            default_value='',
            description='Optional path to custom_classes.txt (auto-detected in models/ if empty)',
        ),
        DeclareLaunchArgument(
            'target_class',
            default_value='ANY',
            description='Filter by custom class name (e.g. hop_vuong, hop_chu_nhat, or ANY)',
        ),
        DeclareLaunchArgument(
            'target_color',
            default_value='ANY',
            description='Filter by HSV color: ANY, DO, VANG, XANH_LA, XANH_DUONG, TRANG',
        ),
        DeclareLaunchArgument(
            'auto_lock_moving',
            default_value='true',
            description='Auto-lock onto matching object that starts moving',
        ),
        DeclareLaunchArgument(
            'enable_follower',
            default_value='false',
            description='Enable 3-DOF Mecanum follower + LiDAR shield',
        ),
        DeclareLaunchArgument(
            'controller_mode',
            default_value='dwb',
            description="Local controller: 'dwb' (built-in 3-DOF DWB), 'nav2_dwb', or 'astar_pid'",
        ),
        DeclareLaunchArgument(
            'launch_nav2_dwb',
            default_value='false',
            description='Also launch Nav2 stack with nav2_params_dwb.yaml for nav2_dwb mode',
        ),
        DeclareLaunchArgument(
            'nav2_params_file',
            default_value=default_dwb_params,
            description='Nav2 DWB parameters YAML file used when launch_nav2_dwb:=true',
        ),
        DeclareLaunchArgument(
            'nav2_global_frame',
            default_value='map',
            description='Global frame for nav2_dwb standoff goals (map with odom fallback)',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation clock (true for Gazebo, false for real robot)',
        ),
        DeclareLaunchArgument(
            'slam',
            default_value='true',
            description='Run SLAM alongside Nav2 when launch_nav2_dwb:=true',
        ),
        DeclareLaunchArgument(
            'map',
            default_value=default_map,
            description='Map YAML path when launch_nav2_dwb:=true and slam:=false',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz2 when launch_nav2_dwb:=true',
        ),
        DeclareLaunchArgument(
            'target_dist',
            default_value='0.55',
            description='Desired standoff distance (m) from rear-mast camera (~28cm from nose)',
        ),
        DeclareLaunchArgument(
            'max_detect_dist',
            default_value='1.60',
            description='Maximum detection distance (meters) so far clutter is ignored',
        ),
        DeclareLaunchArgument(
            'fallback_box_diag_m',
            default_value='0.065',
            description='Fallback target diagonal (m, 0.065m for 4x4x4cm cube) when no Depth',
        ),
        DeclareLaunchArgument(
            'camera_mount',
            default_value='rear_boom',
            description="Mount preset: 'rear_boom' (23.5cm boom inverted), 'rear_mast', 'under'",
        ),
        DeclareLaunchArgument(
            'cam_x_offset_m',
            default_value='auto',
            description="Camera X in base_link ('auto': +0.075 rear_boom, -0.113 rear_mast)",
        ),
        DeclareLaunchArgument(
            'cam_y_offset_m',
            default_value='auto',
            description="Camera RGB lens Y in base_link ('auto': -0.0125 rear_boom, +0.0125 mast)",
        ),
        DeclareLaunchArgument(
            'cam_pitch_deg',
            default_value='auto',
            description="Camera downward tilt deg ('auto': 30.0 rear_boom, 0.0 rear_mast)",
        ),
        DeclareLaunchArgument(
            'flip_camera_180',
            default_value='auto',
            description="Rotate 180 deg ('auto': true rear_boom/under_shelf, false rear_mast)",
        ),
        DeclareLaunchArgument(
            'fps',
            default_value='15',
            description='Astra Pro RGB and Depth frame rate',
        ),
    ]

    def _build_runtime_nodes(context, *_a, **_k):
        mount_val = LaunchConfiguration('camera_mount').perform(context).strip().lower()
        is_under = mount_val in ('under_shelf', 'under', 'legacy')
        is_boom = mount_val not in ('under_shelf', 'under', 'legacy', 'rear_mast')
        preset_name = 'under_shelf' if is_under else ('rear_boom' if is_boom else 'rear_mast')
        raw_flip = flip_camera_180.perform(context).strip().lower()
        resolved_flip = (
            (is_under or is_boom)
            if raw_flip in ('', 'auto')
            else (raw_flip in ('true', '1', 'yes'))
        )

        def _r_float(arg_name: str, default_val: float) -> float:
            raw = LaunchConfiguration(arg_name).perform(context).strip().lower()
            return default_val if raw in ('', 'auto') else float(raw)

        auto_y = (
            (0.036 if resolved_flip else -0.036)
            if is_under
            else (-0.0125 if resolved_flip else 0.0125)
        )
        def_pitch = 2.0 if is_under else (30.0 if is_boom else 0.0)
        cam_pitch = _r_float('cam_pitch_deg', def_pitch)
        p_rad = math.radians(cam_pitch)
        if is_boom:
            auto_x = round(
                0.085 - 0.020 * math.cos(p_rad) - 0.015 * math.sin(p_rad)
                + 0.01712 * math.cos(p_rad),
                3,
            )
        else:
            auto_x = round(
                -0.110 - 0.020 * math.cos(p_rad) + 0.015 * math.sin(p_rad)
                + 0.01712 * math.cos(p_rad),
                3,
            )
        cam_x = _r_float('cam_x_offset_m', 0.240 if is_under else auto_x)
        cam_y = _r_float('cam_y_offset_m', auto_y)

        out_actions = list(setup_fastdds_wifi_unicast())
        out_actions.append(
            LogInfo(
                msg=(
                    f'[Option1 Mount] preset={preset_name} | '
                    f'cam_x={cam_x:+.3f}m cam_y={cam_y:+.4f}m '
                    f'pitch={cam_pitch:.1f}deg flip180={resolved_flip}'
                )
            )
        )
        out_actions.append(
            Node(
                package='mecanum_description',
                executable='astra_yolo_object_tracker.py',
                name='astra_yolo_object_tracker',
                output='screen',
                parameters=[{
                    'camera_mode': camera_mode,
                    'use_compressed': use_compressed,
                    'show_gui': show_gui,
                    'model_path': model_path,
                    'classes_path': classes_path,
                    'target_class': target_class,
                    'target_color': target_color,
                    'auto_lock_moving': auto_lock_moving,
                    'max_depth_m': ParameterValue(max_detect_dist, value_type=float),
                    'fallback_box_diag_m': ParameterValue(fallback_box_diag_m, value_type=float),
                    'flip_camera_180': resolved_flip,
                    'cam_x_offset_m': cam_x,
                    'cam_y_offset_m': cam_y,
                    'cam_pitch_deg': cam_pitch,
                }],
            )
        )
        out_actions.append(
            Node(
                package='mecanum_description',
                executable='astra_object_follower.py',
                name='astra_custom_object_follower',
                output='screen',
                parameters=[{
                    'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
                    'controller_mode': controller_mode,
                    'nav2_global_frame': nav2_global_frame,
                    'target_dist_m': target_dist,
                    'cam_x_offset_m': cam_x,
                    'cam_y_offset_m': cam_y,
                    'cam_pitch_deg': cam_pitch,
                }],
                condition=IfCondition(enable_follower),
            )
        )
        return out_actions

    actions = list(declare_args) + [OpaqueFunction(function=_build_runtime_nodes)]
    if has_astra_pkg:
        start_local_astra = PythonExpression(["'", camera_mode, "' == 'astra'"])
        actions.append(
            IncludeLaunchDescription(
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
        )

    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(nav_launch_file),
            launch_arguments={
                'use_sim_time': use_sim_time,
                'slam': slam,
                'map': map_yaml,
                'params_file': nav2_params_file,
                'rviz': rviz,
            }.items(),
            condition=IfCondition(launch_nav2_dwb),
        )
    )

    return LaunchDescription(actions)
