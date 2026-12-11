"""Launch Level-2 Autonomous Frontier Exploration + Obstacle Avoidance + Auto Map Saver."""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fastdds_unicast import setup_fastdds_wifi_unicast  # noqa: E402, I100


def _setup_real_wifi_dds(context, *_args, **_kwargs):
    """Enable 26-port Wi-Fi unicast discovery automatically when use_sim_time is false."""
    sim_val = LaunchConfiguration('use_sim_time').perform(context).strip().lower()
    if sim_val in ('false', '0', 'no'):
        return setup_fastdds_wifi_unicast()
    return []


def generate_launch_description():
    """Start SLAM Toolbox + Nav2 MPPI Omni + Frontier Auto-Explorer + Auto Map Saver + RViz2."""
    pkg_path = get_package_share_directory('mecanum_description')
    default_params = os.path.join(pkg_path, 'config', 'nav2_params.yaml')
    default_rviz_config = os.path.join(pkg_path, 'rviz', 'mecanum.rviz')
    default_save_prefix = os.path.expanduser('~/mecanum_sim_ws/maps/auto_explored_map')

    use_sim_time = LaunchConfiguration('use_sim_time')
    params_file = LaunchConfiguration('params_file')
    autostart = LaunchConfiguration('autostart')
    use_rviz = LaunchConfiguration('rviz')
    save_map_prefix = LaunchConfiguration('save_map_prefix')
    auto_save_interval_sec = LaunchConfiguration('auto_save_interval_sec')
    pause_after_manual_goal = LaunchConfiguration('pause_after_manual_goal')
    start_paused = LaunchConfiguration('start_paused')

    declare_args = [
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (Gazebo) clock if true, false for real robot',
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Full path to Nav2 + SLAM Toolbox parameters YAML file',
        ),
        DeclareLaunchArgument(
            'autostart',
            default_value='true',
            description='Automatically transition Nav2 lifecycle nodes to active',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz2 showing live Map, Frontiers, Global Plan, and 2D Goal Pose',
        ),
        DeclareLaunchArgument(
            'save_map_prefix',
            default_value=default_save_prefix,
            description='Output file path prefix (without .yaml/.pgm) for automatic map saving',
        ),
        DeclareLaunchArgument(
            'auto_save_interval_sec',
            default_value='15.0',
            description='Periodic interval (seconds) to auto-save map while exploring',
        ),
        DeclareLaunchArgument(
            'pause_after_manual_goal',
            default_value='false',
            description='If true, stay paused after reaching a manual 2D Goal Pose until resumed',
        ),
        DeclareLaunchArgument(
            'start_paused',
            default_value='false',
            description='If true, wait for manual 2D Goal Pose or Publish Point click to start',
        ),
    ]

    nav2_slam_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(
                get_package_share_directory('nav2_bringup'),
                'launch',
                'bringup_launch.py',
            )
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': params_file,
            'slam': 'True',
            'autostart': autostart,
        }.items(),
    )

    node_frontier_explorer = Node(
        package='mecanum_description',
        executable='frontier_explorer.py',
        name='frontier_auto_explorer',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'save_map_prefix': save_map_prefix,
            'auto_save_interval_sec': auto_save_interval_sec,
            'pause_after_manual_goal': pause_after_manual_goal,
            'start_paused': start_paused,
        }],
    )

    node_rviz = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', default_rviz_config],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(use_rviz),
    )

    return LaunchDescription(
        declare_args
        + [
            OpaqueFunction(function=_setup_real_wifi_dds),
            nav2_slam_bringup,
            node_frontier_explorer,
            node_rviz,
        ]
    )
