"""Launch Orbbec Astra Pro Dataset Collector (Headless Pi 5 Streamer OR Laptop Wi-Fi/USB GUI)."""

import glob
import os
import sys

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


def _has_local_uvc_v4l2() -> bool:
    """Return True if a real USB UVC /dev/video* node exists (excluding Pi 5 ISP/codec nodes)."""
    ignore_prefixes = ('rpivid', 'pispbe', 'bcm2835', 'rpi-hevc')
    for sys_dev in sorted(glob.glob('/sys/class/video4linux/video*')):
        name_f = os.path.join(sys_dev, 'name')
        dev_node = os.path.join('/dev', os.path.basename(sys_dev))
        if not os.path.exists(dev_node):
            continue
        try:
            with open(name_f, encoding='utf-8') as f:
                vname = f.read().strip().lower()
            if vname and not vname.startswith(ignore_prefixes):
                return True
        except OSError:
            continue
    return False


def _local_orbbec_usb_status() -> tuple[bool, bool, bool]:
    """Return (has_orbbec_rgb_or_ir, has_ir_sensor, ir_writable) on local USB bus."""
    has_any = False
    has_ir = False
    ir_ok = False
    for dev_dir in glob.glob('/sys/bus/usb/devices/*'):
        vid_f = os.path.join(dev_dir, 'idVendor')
        pid_f = os.path.join(dev_dir, 'idProduct')
        if not (os.path.isfile(vid_f) and os.path.isfile(pid_f)):
            continue
        try:
            with open(vid_f, encoding='utf-8') as fv, open(pid_f, encoding='utf-8') as fp:
                vid = fv.read().strip().lower()
                pid = fp.read().strip().lower()
            if vid == '2bc5':
                has_any = True
                if pid.startswith('04'):
                    has_ir = True
                    with open(os.path.join(dev_dir, 'busnum'), encoding='utf-8') as fb:
                        bus = int(fb.read().strip())
                    with open(os.path.join(dev_dir, 'devnum'), encoding='utf-8') as fd:
                        dev = int(fd.read().strip())
                    ir_ok = os.access(f'/dev/bus/usb/{bus:03d}/{dev:03d}', os.R_OK | os.W_OK)
        except Exception:
            continue
    return has_any, has_ir, ir_ok


def _launch_setup(context, *_args, **_kwargs):
    _inject_local_openni2_env()
    actions = list(setup_fastdds_wifi_unicast())

    req_mode = LaunchConfiguration('camera_mode').perform(context).strip().lower()
    has_display = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    has_local_orbbec, has_ir, ir_writable = _local_orbbec_usb_status()

    try:
        astra_pkg = get_package_share_directory('astra_camera')
        astra_xml = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')
        has_astra_pkg = os.path.isfile(astra_xml)
    except Exception:
        astra_xml = ''
        has_astra_pkg = False

    if req_mode == 'auto':
        if not has_display:
            eff_mode = 'pi_stream'
        elif has_local_orbbec:
            eff_mode = 'webcam'
        else:
            eff_mode = 'remote'
    else:
        eff_mode = req_mode

    use_comp_str = LaunchConfiguration('use_compressed').perform(context).strip().lower()
    use_comp = (eff_mode == 'remote') or (use_comp_str in ('true', '1', 'yes'))

    has_uvc_v4l2 = _has_local_uvc_v4l2()
    if eff_mode in ('pi_stream', 'astra') and has_astra_pkg and has_ir and ir_writable:
        # Neu /dev/video* UVC con nguyen -> tat use_uvc_camera de libuvc khong chiem /dev/video0;
        # Neu libuvc da tach uvcvideo truoc do (mat /dev/video0) -> bat use_uvc_camera de lay RGB!
        use_libuvc_rgb = (eff_mode == 'astra') or (not has_uvc_v4l2)
        actions.append(
            IncludeLaunchDescription(
                AnyLaunchDescriptionSource(astra_xml),
                launch_arguments={
                    'depth_registration': 'false',
                    'enable_depth': 'true',
                    'enable_color': 'true' if use_libuvc_rgb else 'false',
                    'use_uvc_camera': 'true' if use_libuvc_rgb else 'false',
                    'color_fps': '15',
                    'enable_point_cloud': 'false',
                    'enable_colored_point_cloud': 'false',
                    'depth_fps': '15',
                    'enable_ir': 'false',
                    'publish_tf': 'false',
                }.items(),
            )
        )

    actions.append(
        LogInfo(
            msg=(
                f'[Collect-Dataset] Resolved mode={eff_mode} '
                f'(local_orbbec={has_local_orbbec}, uvc_v4l2={has_uvc_v4l2}, '
                f'display={has_display}, compressed={use_comp})'
            )
        )
    )

    actions.append(
        Node(
            package='mecanum_description',
            executable='astra_dataset_collector.py',
            name='astra_dataset_collector',
            output='screen',
            additional_env={
                'QT_IM_MODULE': 'none',
                'GTK_IM_MODULE': 'gtk-im-context-simple',
                'XMODIFIERS': '@im=none',
            },
            parameters=[{
                'camera_mode': eff_mode,
                'use_compressed': use_comp,
                'flip_camera_180': ParameterValue(
                    LaunchConfiguration('flip_camera_180'), value_type=bool
                ),
                'mask_robot_arm': ParameterValue(
                    LaunchConfiguration('mask_robot_arm'), value_type=bool
                ),
                'target_per_class': ParameterValue(
                    LaunchConfiguration('target_per_class'), value_type=int
                ),
                'auto_prelabel': ParameterValue(
                    LaunchConfiguration('auto_prelabel'), value_type=bool
                ),
            }],
        )
    )
    return actions


def generate_launch_description():
    """Start headless Pi 5 camera streamer OR Laptop interactive dataset collector GUI."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_mode',
            default_value='auto',
            description="'auto' (Pi5->pi_stream, Laptop->remote Wi-Fi or local USB), 'webcam'",
        ),
        DeclareLaunchArgument(
            'use_compressed',
            default_value='false',
            description='Subscribe to /camera/color/image_raw/compressed',
        ),
        DeclareLaunchArgument(
            'flip_camera_180',
            default_value='true',
            description='Rotate image 180 deg to match inverted 23.5cm boom camera mount',
        ),
        DeclareLaunchArgument(
            'mask_robot_arm',
            default_value='true',
            description='Exclude HOME 2 arm & orange servo wires from AutoLabel draft box',
        ),
        DeclareLaunchArgument(
            'target_per_class',
            default_value='460',
            description='Target image count per color class before auto-pausing',
        ),
        DeclareLaunchArgument(
            'auto_prelabel',
            default_value='true',
            description='Automatically generate draft YOLO .txt bounding boxes while capturing',
        ),
        OpaqueFunction(function=_launch_setup),
    ])
