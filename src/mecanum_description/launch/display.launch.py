"""Launch RViz2 and robot_state_publisher to inspect the Mecanum + 4-DOF Arm URDF model."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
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
    camera_mount = LaunchConfiguration('camera_mount')
    cam_pitch_deg = LaunchConfiguration('cam_pitch_deg')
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

    declare_camera_mount_cmd = DeclareLaunchArgument(
        'camera_mount',
        default_value='rear_boom',
        description="Camera mount: 'rear_boom' (23.5cm boom inverted), 'rear_mast', 'under_shelf'",
    )

    declare_cam_pitch_cmd = DeclareLaunchArgument(
        'cam_pitch_deg',
        default_value='auto',
        description="Camera pitch deg ('auto': 30.0 with arm, 0.0 armless Option 2)",
    )

    declare_rviz_config_cmd = DeclareLaunchArgument(
        'rviz_config',
        default_value=default_rviz_config,
        description='Full path to the RViz configuration file',
    )

    robot_description_config = ParameterValue(
        Command([
            'xacro ', xacro_file,
            ' show_arm:=', show_arm,
            ' camera_mount:=', camera_mount,
            ' cam_pitch_deg:=', cam_pitch_deg,
        ]),
        value_type=str,
    )

    # Khởi tạo thanh trượt khớp đúng tư thế HOME 2 mới {30°, 0°, 180°, 180°, 90°} (né cam gầm)
    home_zeros = {
        'arm_ch0_joint': math.radians(30.0),
        'arm_ch3_joint': math.radians(0.0),
        'arm_ch7_joint': math.radians(180.0),
        'arm_ch11_joint': math.radians(180.0),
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

    # Hiển thị trực quan tia nhìn Camera chúc thực 45° (thanh ngang 23.5cm treo ngược) + hộp 24.6cm
    fov_marker_py = (
        'import math, rclpy; '
        'from rclpy.node import Node; '
        'from geometry_msgs.msg import Point; '
        'from visualization_msgs.msg import Marker, MarkerArray; '
        'rclpy.init(); n = Node("cam_fov_viz"); '
        'p = n.create_publisher(MarkerArray, "/camera_fov_markers", 10); '
        'cam = Point(x=0.0723, y=-0.0125, z=0.3972); '
        'box_c = Point(x=0.416, y=0.0, z=0.020); '
        't_far = 0.3972 / math.sin(math.radians(45.0 - 18.0)); '
        'xf = 0.0723 + min(1.35, t_far) * math.cos(math.radians(27.0)); '
        'far_p = Point(x=xf, y=-0.0125, z=0.0); '
        't_near = 0.3972 / math.sin(math.radians(45.0 + 18.0)); '
        'near_p = Point(x=0.0723 + t_near * math.cos(math.radians(63.0)), y=-0.0125, z=0.0); '
        'def tick():\n'
        '  ma = MarkerArray()\n'
        '  m_box = Marker(); m_box.header.frame_id = "base_link"\n'
        '  m_box.ns = "demo_box"; m_box.id = 0\n'
        '  m_box.type = Marker.CUBE; m_box.action = Marker.ADD\n'
        '  m_box.pose.position = box_c; m_box.pose.orientation.w = 1.0\n'
        '  m_box.scale.x = m_box.scale.y = m_box.scale.z = 0.040\n'
        '  m_box.color.r, m_box.color.g, m_box.color.b, m_box.color.a = (0.95, 0.18, 0.18, 0.92)\n'
        '  m_ray = Marker(); m_ray.header.frame_id = "base_link"\n'
        '  m_ray.ns = "cam_ray"; m_ray.id = 1\n'
        '  m_ray.type = Marker.LINE_LIST; m_ray.action = Marker.ADD; m_ray.scale.x = 0.004\n'
        '  m_ray.color.r, m_ray.color.g, m_ray.color.b, m_ray.color.a = (0.15, 0.92, 1.0, 0.85)\n'
        '  m_ray.points = [cam, box_c]\n'
        '  m_fov = Marker(); m_fov.header.frame_id = "base_link"\n'
        '  m_fov.ns = "cam_fov"; m_fov.id = 2\n'
        '  m_fov.type = Marker.LINE_LIST; m_fov.action = Marker.ADD; m_fov.scale.x = 0.002\n'
        '  m_fov.color.r, m_fov.color.g, m_fov.color.b, m_fov.color.a = (1.0, 0.88, 0.20, 0.48)\n'
        '  m_fov.points = [cam, near_p, cam, far_p]\n'
        '  ma.markers = [m_box, m_ray, m_fov]; p.publish(ma)\n'
        'n.create_timer(0.5, tick); rclpy.spin(n)'
    )
    node_cam_fov_viz = ExecuteProcess(
        cmd=['python3', '-c', fov_marker_py],
        output='log',
    )

    return LaunchDescription([
        declare_gui_cmd,
        declare_show_arm_cmd,
        declare_camera_mount_cmd,
        declare_cam_pitch_cmd,
        declare_rviz_config_cmd,
        node_robot_state_publisher,
        node_joint_state_publisher_gui,
        node_cam_fov_viz,
        node_rviz,
    ])
