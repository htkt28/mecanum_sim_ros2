"""Launch RViz2 and robot_state_publisher to inspect the Mecanum + 4-DOF Arm URDF model."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Generate launch description for URDF visualization with 4-DOF arm at Home pose."""
    pkg_path = get_package_share_directory('mecanum_description')
    xacro_file = os.path.join(pkg_path, 'urdf', 'robot_core.xacro')
    default_rviz_config = os.path.join(pkg_path, 'rviz', 'display.rviz')

    use_gui = LaunchConfiguration('gui')
    show_arm = LaunchConfiguration('show_arm')
    rviz_config = LaunchConfiguration('rviz_config')

    declare_gui_cmd = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description='Start joint_state_publisher_gui for interactive arm & wheel testing',
    )

    declare_show_arm_cmd = DeclareLaunchArgument(
        'show_arm',
        default_value='true',
        description='Render 4-DOF robotic arm on front 7x10cm bracket in RViz',
    )

    declare_rviz_config_cmd = DeclareLaunchArgument(
        'rviz_config',
        default_value=default_rviz_config,
        description='Full path to the RViz configuration file',
    )

    robot_description_config = ParameterValue(
        Command(['xacro ', xacro_file, ' show_arm:=', show_arm]),
        value_type=str,
    )

    # Khởi tạo thanh trượt khớp đúng tư thế Home thực tế {170°, 0°, 180°, 0°, 90°}
    home_zeros = {
        'arm_ch0_joint': math.radians(170.0),
        'arm_ch3_joint': math.radians(0.0),
        'arm_ch7_joint': math.radians(180.0),
        'arm_ch11_joint': math.radians(0.0),
        'arm_ch15_joint': math.radians(90.0),
    }

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_config}],
    )

    node_joint_state_publisher_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        output='screen',
        parameters=[{'zeros': home_zeros}],
        condition=IfCondition(use_gui),
    )

    node_rviz = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
    )

    return LaunchDescription([
        declare_gui_cmd,
        declare_show_arm_cmd,
        declare_rviz_config_cmd,
        node_robot_state_publisher,
        node_joint_state_publisher_gui,
        node_rviz,
    ])
