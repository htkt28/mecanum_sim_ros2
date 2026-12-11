"""Launch Option 3: Custom YOLO11n Box Recognition + A* Obstacle Avoidance + 4-DOF Arm Picker."""

import glob
import math
import os
import subprocess
import sys
import termios
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fastdds_unicast import setup_fastdds_wifi_unicast  # noqa: E402, I100


def _inject_local_openni2_env() -> None:
    """Expose user-space OpenNI2 / libuvc / ROS Jazzy shared libraries under .local_deps."""
    for base in (
        os.path.expanduser('~/mecanum_sim_ws/.local_deps'),
        os.path.expanduser('~/mecanum_box_follower_ws/.local_deps'),
    ):
        for lib_dir in (
            os.path.join(base, 'usr', 'lib', 'aarch64-linux-gnu'),
            os.path.join(base, 'opt', 'ros', 'jazzy', 'lib'),
        ):
            if os.path.isdir(lib_dir):
                cur_ld = os.environ.get('LD_LIBRARY_PATH', '')
                if lib_dir not in cur_ld.split(':'):
                    os.environ['LD_LIBRARY_PATH'] = f'{lib_dir}:{cur_ld}' if cur_ld else lib_dir
        redist = os.path.join(base, 'usr', 'lib', 'aarch64-linux-gnu', 'OpenNI2', 'Drivers')
        if os.path.isdir(redist) and not os.environ.get('OPENNI2_REDIST'):
            os.environ['OPENNI2_REDIST'] = redist


def _astra_ir_usb_status() -> tuple[bool, bool]:
    """Return (found_ir_usb, is_writable) for Orbbec 2bc5:04xx IR Depth sensor."""
    for dev_dir in glob.glob('/sys/bus/usb/devices/*'):
        vid_f = os.path.join(dev_dir, 'idVendor')
        pid_f = os.path.join(dev_dir, 'idProduct')
        if not (os.path.isfile(vid_f) and os.path.isfile(pid_f)):
            continue
        try:
            with open(vid_f, encoding='utf-8') as fv, open(pid_f, encoding='utf-8') as fp:
                vid = fv.read().strip().lower()
                pid = fp.read().strip().lower()
            if vid == '2bc5' and pid.startswith('04'):
                with open(os.path.join(dev_dir, 'busnum'), encoding='utf-8') as fb:
                    bus = int(fb.read().strip())
                with open(os.path.join(dev_dir, 'devnum'), encoding='utf-8') as fd:
                    dev = int(fd.read().strip())
                return True, os.access(f'/dev/bus/usb/{bus:03d}/{dev:03d}', os.R_OK | os.W_OK)
        except Exception:
            continue
    return False, False


def _probe_ld14_and_esp32_ports() -> tuple[str | None, str | None]:
    """Scan /dev/ttyUSB* and /dev/ttyACM* non-intrusively to separate LD14 (0x54 0x2c) & ESP32."""
    candidates = sorted(glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*'))
    lidar_port = None
    esp32_ports: list[str] = []

    for port in candidates:
        fd = None
        try:
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | termios.B115200
            attrs[3] = 0
            attrs[4] = termios.B115200
            attrs[5] = termios.B115200
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            time.sleep(0.16)
            sample = b''
            try:
                sample = os.read(fd, 384)
            except BlockingIOError:
                pass
            os.close(fd)
            fd = None
            if b'\x54\x2c' in sample:
                lidar_port = port
            else:
                esp32_ports.append(port)
        except Exception:
            if fd is not None:
                try:
                    os.close(fd)
                except Exception:
                    pass
    esp32_port = esp32_ports[0] if esp32_ports else None
    return lidar_port, esp32_port


def _launch_setup(context, *_args, **_kwargs):
    """Build runtime nodes for Pi 5 (Camera + Auto-LiDAR + Arm Picker) or Laptop Viewer."""
    cam_mode_val = LaunchConfiguration('camera_mode').perform(context).strip().lower()
    use_lidar_val = LaunchConfiguration('use_lidar').perform(context).strip().lower()
    direct_ser_val = LaunchConfiguration('use_direct_serial').perform(context).strip().lower()
    serial_arg = LaunchConfiguration('serial_port').perform(context).strip()
    mount_val = LaunchConfiguration('camera_mount').perform(context).strip().lower()

    is_under = mount_val in ('under_shelf', 'under', 'legacy')
    is_boom = mount_val not in ('under_shelf', 'under', 'legacy', 'rear_mast')
    preset_name = 'under_shelf' if is_under else ('rear_boom' if is_boom else 'rear_mast')
    raw_flip = LaunchConfiguration('flip_camera_180').perform(context).strip().lower()
    if raw_flip in ('', 'auto'):
        resolved_flip = is_under or is_boom
    else:
        resolved_flip = raw_flip in ('true', '1', 'yes')

    def _resolve_float(arg_name: str, default_val: float) -> float:
        raw = LaunchConfiguration(arg_name).perform(context).strip().lower()
        return default_val if raw in ('', 'auto') else float(raw)

    # Thanh ngang 2x2x23.5cm từ mặt trước cột cũ (x=-15cm -> +8.5cm, z:46->48cm) + cam treo ngược
    # 180° chúc thực 45.0° (yaw=-1.5°): dx=-0.0977m, dy=-0.0125m, dz=+0.3070m so với O_0
    def_pitch = 2.0 if is_under else (45.0 if is_boom else 30.0)
    resolved_cam_pitch = _resolve_float('cam_pitch_deg', def_pitch)
    resolved_cam_yaw = _resolve_float('cam_yaw_deg', -1.5 if is_boom else 0.0)
    p_rad = math.radians(resolved_cam_pitch)
    if is_under:
        def_dx, def_dz = 0.100, -0.060
    elif is_boom:
        boom_x_b = (
            0.085 - 0.020 * math.cos(p_rad) - 0.015 * math.sin(p_rad) + 0.01712 * math.cos(p_rad)
        )
        boom_z_f = (
            0.444 - 0.020 * math.sin(p_rad) - 0.015 * math.cos(p_rad) - 0.01712 * math.sin(p_rad)
        )
        def_dx = round(boom_x_b - 0.170, 4)
        def_dz = round(boom_z_f - 0.100, 4)
    else:
        mast_x_b = (
            -0.110 - 0.020 * math.cos(p_rad) + 0.015 * math.sin(p_rad) + 0.01712 * math.cos(p_rad)
        )
        mast_z_f = (
            0.496 + 0.020 * math.sin(p_rad) + 0.015 * math.cos(p_rad) - 0.01712 * math.sin(p_rad)
        )
        def_dx = round(mast_x_b - 0.170, 4)
        def_dz = round(mast_z_f - 0.100, 4)

    auto_dy = (
        (0.036 if resolved_flip else -0.036)
        if is_under
        else (-0.0125 if resolved_flip else 0.0125)
    )
    resolved_cam_dx = _resolve_float('cam_dx_m', def_dx)
    resolved_cam_dy = _resolve_float('cam_dy_m', auto_dy)
    resolved_cam_dz = _resolve_float('cam_dz_m', def_dz)
    resolved_grasp_x_off = _resolve_float('grasp_x_offset_m', 0.010 if is_under else 0.000)
    resolved_grasp_y_off = _resolve_float('grasp_y_offset_m', 0.000 if is_under else 0.020)

    actions = list(setup_fastdds_wifi_unicast())
    actions.append(
        LogInfo(
            msg=(
                f'[Camera-Mount] preset={preset_name} | '
                f'dx={resolved_cam_dx:+.4f}m dy={resolved_cam_dy:+.4f}m '
                f'y_off={resolved_grasp_y_off:+.3f}m dz={resolved_cam_dz:+.4f}m '
                f'pitch={resolved_cam_pitch:.1f}deg yaw={resolved_cam_yaw:+.1f}deg '
                f'flip180={resolved_flip}'
            )
        )
    )
    resolved_direct_serial = direct_ser_val
    if cam_mode_val != 'pi_viewer' and direct_ser_val == 'auto':
        try:
            res_br = subprocess.run(
                ['pgrep', '-f', 'esp32_bridge.py'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if res_br.returncode == 0:
                resolved_direct_serial = 'false'
                actions.append(
                    LogInfo(
                        msg=(
                            '[Auto-ESP32] esp32_bridge.py da chay -> chia se ESP32 '
                            'qua ROS 2 (/cmd_vel & /arm/*) khong xung dot cong USB!'
                        )
                    )
                )
        except Exception:
            pass

    _inject_local_openni2_env()
    eff_cam_mode = LaunchConfiguration('camera_mode').perform(context).strip()
    if cam_mode_val == 'astra':
        try:
            astra_pkg = get_package_share_directory('astra_camera')
            astra_launch = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')
            ir_found, ir_writable = _astra_ir_usb_status()
            if os.path.isfile(astra_launch) and (not ir_found or ir_writable):
                actions.append(
                    LogInfo(
                        msg='[Astra-Depth] OpenNI2 16-bit IR Depth + Hybrid UVC RGB ACTIVE!'
                    )
                )
                actions.append(
                    IncludeLaunchDescription(
                        AnyLaunchDescriptionSource(astra_launch),
                        launch_arguments={
                            'depth_registration': 'false',
                            'enable_point_cloud': 'false',
                            'enable_colored_point_cloud': 'false',
                            'enable_color': 'false',
                            'color_fps': LaunchConfiguration('fps'),
                            'depth_fps': LaunchConfiguration('fps'),
                            'enable_ir': 'false',
                        }.items(),
                    )
                )
            else:
                eff_cam_mode = 'webcam'
                actions.append(
                    LogInfo(
                        msg=(
                            '[Astra-Depth] USB 2bc5:0403 chua mo quyen udev '
                            '(chay 1 lan: sudo bash ~/mecanum_sim_ws/enable_astra_udev.sh) '
                            '-> chay V4L2 RGB (Gamma=155) + dinh vi 3D giao tia 45 deg!'
                        )
                    )
                )
        except Exception:
            eff_cam_mode = 'webcam'

    resolved_esp32 = serial_arg
    if cam_mode_val != 'pi_viewer' and use_lidar_val in ('auto', 'true', '1', 'yes'):
        lidar_already_running = False
        try:
            res = subprocess.run(
                ['pgrep', '-f', 'ldlidar_sl_ros2_node'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            lidar_already_running = (res.returncode == 0)
        except Exception:
            lidar_already_running = False

        has_ldlidar_pkg = False
        try:
            get_package_share_directory('ldlidar_sl_ros2')
            has_ldlidar_pkg = True
        except Exception:
            has_ldlidar_pkg = False

        if lidar_already_running:
            actions.append(
                LogInfo(msg='[Auto-LiDAR] ldlidar_sl_ros2_node da chay -> dung chung /scan!')
            )
        elif has_ldlidar_pkg:
            det_lidar, det_esp32 = _probe_ld14_and_esp32_ports()
            if serial_arg.lower() == 'auto' and det_esp32:
                resolved_esp32 = det_esp32
            if det_lidar or use_lidar_val in ('true', '1', 'yes'):
                l_port = det_lidar or '/dev/ttyUSB0'
                actions.append(
                    LogInfo(
                        msg=(
                            f'[Auto-LiDAR] Bat LD14 tren {l_port} cho quy dao A* ne vat can '
                            f'(ESP32={resolved_esp32})'
                        )
                    )
                )
                actions.append(
                    Node(
                        package='ldlidar_sl_ros2',
                        executable='ldlidar_sl_ros2_node',
                        name='ldlidar_publisher_ld14',
                        output='screen',
                        parameters=[
                            {'product_name': 'LDLiDAR_LD14'},
                            {'laser_scan_topic_name': 'scan_raw'},
                            {'point_cloud_2d_topic_name': 'pointcloud2d'},
                            {'frame_id': 'laser_frame'},
                            {'port_name': l_port},
                            {'serial_baudrate': 115200},
                            {'laser_scan_dir': True},
                            {'enable_angle_crop_func': False},
                            {'angle_crop_min': 135.0},
                            {'angle_crop_max': 225.0},
                        ],
                    )
                )
                actions.append(
                    Node(
                        package='mecanum_description',
                        executable='lidar_scan_filter.py',
                        name='lidar_scan_filter',
                        output='screen',
                        parameters=[{
                            'input_topic': '/scan_raw',
                            'output_topic': '/scan',
                            'use_sim_time': False,
                        }],
                    )
                )

    node_name = (
        'box_arm_laptop_viewer' if cam_mode_val == 'pi_viewer' else 'astra_box_arm_picker'
    )
    actions.append(
        Node(
            package='mecanum_description',
            executable='astra_box_arm_picker.py',
            name=node_name,
            output='screen',
            additional_env={
                'QT_IM_MODULE': 'none',
                'GTK_IM_MODULE': 'gtk-im-context-simple',
                'XMODIFIERS': '@im=none',
            },
            parameters=[{
                'camera_mode': eff_cam_mode,
                'use_compressed': LaunchConfiguration('use_compressed'),
                'show_gui': LaunchConfiguration('show_gui'),
                'target_color': ParameterValue(
                    LaunchConfiguration('target_color'), value_type=str
                ),
                'use_direct_serial': ParameterValue(resolved_direct_serial, value_type=str),
                'serial_port': resolved_esp32,
                'auto_reach_hover': LaunchConfiguration('auto_reach_hover'),
                'auto_grasp_when_stable': LaunchConfiguration('auto_grasp_when_stable'),
                'auto_release_at_home2': LaunchConfiguration('auto_release_at_home2'),
                'enable_arm': LaunchConfiguration('enable_arm'),
                'center_box_in_camera': LaunchConfiguration('center_box_in_camera'),
                'hover_z_offset_m': LaunchConfiguration('hover_z_offset_m'),
                'box_size_m': LaunchConfiguration('box_size_m'),
                'grasp_z_offset_m': LaunchConfiguration('grasp_z_offset_m'),
                'grasp_x_offset_m': resolved_grasp_x_off,
                'grasp_y_offset_m': resolved_grasp_y_off,
                'enable_base_approach': LaunchConfiguration('enable_base_approach'),
                'cam_dx_m': resolved_cam_dx,
                'cam_dy_m': resolved_cam_dy,
                'cam_dz_m': resolved_cam_dz,
                'cam_pitch_deg': resolved_cam_pitch,
                'cam_yaw_deg': resolved_cam_yaw,
                'flip_camera_180': resolved_flip,
                'base_forward_deg': LaunchConfiguration('base_forward_deg'),
            }],
        )
    )
    return actions


def generate_launch_description():
    """Generate launch description for Option 3 on Raspberry Pi 5 or Laptop Remote Viewer."""
    return LaunchDescription([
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
            'use_lidar',
            default_value='auto',
            description="'auto' starts LD14 /scan for A* obstacle avoidance if plugged in",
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
            'auto_grasp_when_stable',
            default_value='true',
            description='Automatically descend & clamp box once hovering stably over box',
        ),
        DeclareLaunchArgument(
            'auto_release_at_home2',
            default_value='true',
            description='Automatically open gripper upon reaching HOME 2 and resume searching',
        ),
        DeclareLaunchArgument(
            'enable_arm',
            default_value='true',
            description='Enable 4-DOF arm servos (false folds to HOME 2, cuts PWM & locks OFF)',
        ),
        DeclareLaunchArgument(
            'center_box_in_camera',
            default_value='true',
            description='Align box to camera optical center (u=320px, Y=+3.6cm) with CH0 yaw comp',
        ),
        DeclareLaunchArgument(
            'hover_z_offset_m',
            default_value='0.035',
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
            'camera_mount',
            default_value='rear_boom',
            description="Mount preset: 'rear_boom' (23.5cm boom inverted), 'rear_mast', 'under'",
        ),
        DeclareLaunchArgument(
            'grasp_x_offset_m',
            default_value='auto',
            description="Forward jaw offset in meters ('auto': 0.000 rear_boom, 0.010 under)",
        ),
        DeclareLaunchArgument(
            'grasp_y_offset_m',
            default_value='auto',
            description="Lateral jaw offset in meters (+Y shifts gripper LEFT; 'auto': +0.020)",
        ),
        DeclareLaunchArgument(
            'enable_base_approach',
            default_value='true',
            description='Allow Mecanum chassis A* approach + pulse-nudge into 24.6cm sweet spot',
        ),
        DeclareLaunchArgument(
            'cam_dx_m',
            default_value='auto',
            description="Camera X vs O_0 ('auto': -0.0950 rear_boom, -0.275 rear_mast, +0.100)",
        ),
        DeclareLaunchArgument(
            'cam_dy_m',
            default_value='auto',
            description="Camera RGB lens Y vs O_0 ('auto': -0.0125 rear_boom inverted, +0.0125)",
        ),
        DeclareLaunchArgument(
            'cam_dz_m',
            default_value='auto',
            description="Camera optical Z vs O_0 ('auto': +0.3124 rear_boom, +0.411 rear_mast)",
        ),
        DeclareLaunchArgument(
            'cam_pitch_deg',
            default_value='auto',
            description="Camera downward tilt deg ('auto': 45.0 rear_boom, 30.0 rear_mast)",
        ),
        DeclareLaunchArgument(
            'cam_yaw_deg',
            default_value='auto',
            description="Camera horizontal yaw deg ('auto': -1.5 rear_boom, 0.0 otherwise)",
        ),
        DeclareLaunchArgument(
            'flip_camera_180',
            default_value='auto',
            description="Rotate image 180 deg ('auto': true rear_boom/under, false rear_mast)",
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
        OpaqueFunction(function=_launch_setup),
    ])
