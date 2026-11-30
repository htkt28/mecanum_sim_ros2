"""Launch Option 3: Custom YOLO11n Box Recognition + 4-DOF Smooth Arm Picker."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Generate launch description for Option 3 on Raspberry Pi 5 or Laptop Remote Viewer."""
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
    target_color = LaunchConfiguration('target_color')
    use_direct_serial = LaunchConfiguration('use_direct_serial')
    serial_port = LaunchConfiguration('serial_port')
    auto_reach_hover = LaunchConfiguration('auto_reach_hover')
    hover_z_offset_m = LaunchConfiguration('hover_z_offset_m')
    box_size_m = LaunchConfiguration('box_size_m')
    grasp_z_offset_m = LaunchConfiguration('grasp_z_offset_m')
    enable_base_approach = LaunchConfiguration('enable_base_approach')
    cam_dx_m = LaunchConfiguration('cam_dx_m')
    cam_dy_m = LaunchConfiguration('cam_dy_m')
    cam_dz_m = LaunchConfiguration('cam_dz_m')
    cam_pitch_deg = LaunchConfiguration('cam_pitch_deg')
    base_forward_deg = LaunchConfiguration('base_forward_deg')
    fps = LaunchConfiguration('fps')

    declare_args = [
        DeclareLaunchArgument(
            'camera_mode',
            default_value='astra',
            description="Mode: 'astra' (Pi 5 AI+Arm), 'pi_viewer' (Laptop HUD), or 'webcam'",
        ),
        DeclareLaunchArgument(
            'use_compressed',
            default_value='false',
            description='Subscribe to /camera/color/image_raw/compressed',
        ),
        DeclareLaunchArgument(
            'show_gui',
            default_value='true',
            description='Auto-disabled on headless Pi 5; shows HUD window when DISPLAY exists',
        ),
        DeclareLaunchArgument(
            'target_color',
            default_value='ANY',
            description='Filter box color: ANY, DO, VANG, XANH_LA, XANH_DUONG',
        ),
        DeclareLaunchArgument(
            'use_direct_serial',
            default_value='auto',
            description="'auto' uses esp32_bridge if running, else opens ESP32 USB directly",
        ),
        DeclareLaunchArgument(
            'serial_port',
            default_value='auto',
            description="'auto' detects ESP32 ttyUSB port while skipping LD14 LiDAR",
        ),
        DeclareLaunchArgument(
            'auto_reach_hover',
            default_value='true',
            description='Automatically reach arm smoothly over detected box right away',
        ),
        DeclareLaunchArgument(
            'hover_z_offset_m',
            default_value='0.030',
            description='Height (meters) above box center when hovering/reaching toward box',
        ),
        DeclareLaunchArgument(
            'box_size_m',
            default_value='0.040',
            description='Physical cube edge width in meters (e.g. 0.040 for 4cm, 0.055 for 5.5cm)',
        ),
        DeclareLaunchArgument(
            'grasp_z_offset_m',
            default_value='0.000',
            description='Extra vertical offset (meters) added to detected box Z height',
        ),
        DeclareLaunchArgument(
            'enable_base_approach',
            default_value='false',
            description='Allow Mecanum chassis fine approach via /cmd_vel when box is far',
        ),
        DeclareLaunchArgument(
            'cam_dx_m',
            default_value='0.080',
            description='Camera X position relative to arm base O_0 (+forward in meters)',
        ),
        DeclareLaunchArgument(
            'cam_dy_m',
            default_value='0.000',
            description='Camera Y position relative to arm base O_0 (+left in meters)',
        ),
        DeclareLaunchArgument(
            'cam_dz_m',
            default_value='0.015',
            description='Camera Z height relative to arm base O_0 (+up in meters)',
        ),
        DeclareLaunchArgument(
            'cam_pitch_deg',
            default_value='27.0',
            description='Camera downward tilt angle in degrees',
        ),
        DeclareLaunchArgument(
            'base_forward_deg',
            default_value='90.0',
            description='Servo angle of CH0 when the arm points straight forward (+X)',
        ),
        DeclareLaunchArgument(
            'fps',
            default_value='15',
            description='Astra Pro RGB and Depth frame rate',
        ),
    ]

    actions = list(declare_args)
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

    node_box_arm_picker = Node(
        package='mecanum_description',
        executable='astra_box_arm_picker.py',
        name='astra_box_arm_picker',
        output='screen',
        parameters=[{
            'camera_mode': camera_mode,
            'use_compressed': use_compressed,
            'show_gui': show_gui,
            'target_color': ParameterValue(target_color, value_type=str),
            'use_direct_serial': ParameterValue(use_direct_serial, value_type=str),
            'serial_port': ParameterValue(serial_port, value_type=str),
            'auto_reach_hover': auto_reach_hover,
            'hover_z_offset_m': hover_z_offset_m,
            'box_size_m': box_size_m,
            'grasp_z_offset_m': grasp_z_offset_m,
            'enable_base_approach': enable_base_approach,
            'cam_dx_m': cam_dx_m,
            'cam_dy_m': cam_dy_m,
            'cam_dz_m': cam_dz_m,
            'cam_pitch_deg': cam_pitch_deg,
            'base_forward_deg': base_forward_deg,
        }],
    )
    actions.append(node_box_arm_picker)

    return LaunchDescription(actions)
