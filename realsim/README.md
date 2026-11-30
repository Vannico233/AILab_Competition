# Franka 托盘 RGB-D 定位

## 用四张 ArUco 测托盘姿态

标签布局为左下 ID 0、左上 ID 1、右下 ID 2、右上 ID 3。从 RGB 找各标签中心，再用对齐深度得到四个 3D 点。托盘原点是四个标签中心的平均位置，`+X` 从左列指向右列，`+Y` 从下排指向上排，`+Z` 是两条轴的叉积。四点联合估计扩大了方向计算的基线，可抑制单张标签角点噪声引起的姿态跳动。四张标签必须位于同一平面。识别结果有缺失、重复、位置交换，或深度不符合矩形布局时，该帧跳过。

`board_width_m` 和 `board_height_m` 是标签中心间距。默认的 164 mm 和 78 mm 来自本机这块托盘的实拍估计。装到另一块托盘或做精度验收时，先用尺量中心间距并传入实测值。节点将对边长度与标定间距比较，容差为 18%，同时检查对边闭合、直角和朝向。实时模式对每一帧独立计算。

```bash
source /opt/ros/humble/setup.zsh
/usr/bin/python3 /home/ubuntu/realsim/tray_pose.py --ros-args -p mode:=aruco_board
```

查看 `/tray_pose/pose`。橙色调试图和历史报告可用于查看此前摆放，新模式的实时窗口会绘制托盘红、绿、蓝三轴。生产进程可加 `-p show_image:=false`。

### 验收步骤

1. **静止重复性。** 固定相机和托盘，保证四张标签可见，连续测 6 秒。项目验收线为至少 30 个同步帧、有效位姿率 ≥90%、姿态偏差 P90 ≤2°、位置偏差 P90 ≤3 mm。姿态采用相对于该批四元数均值的三维旋转角，位置采用相对于该批中心位置中位数的欧氏距离。验收程序同时给出单标签 ID 3 的结果作为对照。

   ```bash
   /usr/bin/python3 /home/ubuntu/realsim/verify_tray_pose.py --seconds 6 \
     --report /home/ubuntu/realsim/artifacts/tray_zero.json
   ```

2. **实物转角。** 用角度工装把托盘绕初始托盘 `+Z` 分别转到 +15°、−15°、+30°、−30°。每个角度等托盘静止后采 6 秒。保持相机固定，分别检查相对转角的符号和绝对误差 ≤2°。下面是 +15° 的命令。

   ```bash
   /usr/bin/python3 /home/ubuntu/realsim/verify_tray_pose.py --seconds 6 \
     --reference /home/ubuntu/realsim/artifacts/tray_zero.json --expected-yaw-deg 15 \
     --report /home/ubuntu/realsim/artifacts/tray_plus_15.json
   ```

3. **故障注入。** 运行下列回归测试，覆盖标签缺失、重复、ID 3 对调、深度空洞和错误深度，以及已知正负转角。现场可以遮住 ID 3 并确认 `/tray_pose/pose` 停止发布，恢复视线后重新输出。

   ```bash
   cd /home/ubuntu/realsim
   /usr/bin/python3 -B -m unittest discover -s tests -v
   ```

验收命令输出 JSON，任一项目失败时返回非零状态。设定的角度误差和重复性阈值是本项目验收线。相机坐标到 Franka 基座的绝对误差需要另用外参和实物基准测量。

## 比赛链路里的托盘朝向

`原始深度 + 深度相机 CameraInfo → tray_orientation.py → /tray_orientation/pose`

这是纯深度方案，使用 CPU、OpenCV 和 NumPy。程序在一块空台面上拟合支撑平面，筛出托盘区域中高于台面的点，把点投影到台面后拟合矩形。矩形长边给出朝向轴，台面法向给出竖直方向。RealSense SDK 可留在采集端，也可使用赛方提供的标准 ROS 2 深度输入。

容器里正常运行 `./camera.sh` 后，在宿主机终端运行：

```bash
source /opt/ros/humble/setup.zsh
/usr/bin/python3 /home/ubuntu/realsim/tray_orientation.py
```

在深度窗口先框完整托盘及周围少量台面，再框一块独立的空台面，每次按 Enter。姿态有效时窗口会显示坐标轴，红轴沿托盘长边。`Esc` 退出。部署时可以预先设定 `tray_roi` 和 `table_roi`，格式都是 `[u,v,width,height]`，并设置 `show_image:=false`。默认相机是 `/camera/agentview`，可用 `camera`、`depth_topic` 和 `info_topic` 接入比赛话题。目标高于台面的默认选取区间为 12–200 mm，可按实物调整 `min_height_m` 和 `max_height_m`。

```bash
ros2 topic echo /tray_orientation/pose geometry_msgs/msg/PoseStamped
```

消息的 `position` 是拟合矩形在支撑平面上的中心。`orientation` 是相机深度光学坐标下的四元数。对称矩形的长轴相差 180° 时等价。需要知道托盘开口朝哪一端时，用单侧缺口、把手或标签补足朝向。此方法适用于平放、长边明显且深度轮廓完整的托盘。夹爪控制侧可按消息时间戳将长轴变换到机器人基座，并计算 `yaw = atan2(axis_y, axis_x)`。

如果现有链路直接传 Python 数组，可以导入 `depth_geometry.py`，它只依赖 OpenCV 和 NumPy。`depth_rays(width, height, tuple(K.ravel()), tuple(D))` 根据内参生成射线。`estimate_tray(depth_m, rays, tray_roi, table_roi)` 返回台面上的中心、`3×3` 旋转矩阵和长宽比。旋转矩阵的第一列是长轴方向，第三列是台面法向。`depth_m` 是以米为单位的二维轴向深度，无效像素用 `0` 或 `NaN`。

## RealSense 采集和对齐复现

RealSense Viewer、`librealsense`（含 `rs.align`）和 ROS 2 驱动都有公开源码。相机的 D400 设备固件由厂商另行发布。到比赛现场只运行采集和定位节点即可，Viewer 用于现场检查。软件对齐的两种接法是：

- 上游已有 SDK 对齐深度时，让 RGB 路径订阅 `/camera/agentview/aligned_depth_to_color/image_raw`。直接用 SDK 时，在同一 `frameset` 上调用 `rs.align(rs.stream.color).process(frames)`。
- 上游只有原始流时，可用 `/usr/bin/python3 /home/ubuntu/realsim/align_depth.py`，从原始深度、两路内参和深度到 RGB 的光学 TF 重投影。输出 `/camera/agentview/software_aligned_depth/image_raw`，编码为 `32FC1`，带 RGB 光学帧和时间戳。RGB 路径通过 `-p depth_topic:=/camera/agentview/software_aligned_depth/image_raw` 选用。空洞保持无效值，软件对齐与 SDK 对齐都受外参精度和真实遮挡影响。

关闭同一台相机的其他采集程序时，可以用 `/usr/local/bin/realsense-viewer` 检查原始流，或打开 `/usr/local/bin/rs-align` 并选 **Align to color** 查看半透明叠加。这里保存了 [实际采集的对齐对照](artifacts/agentview/alignment.png)、[相机参数](artifacts/agentview/camera.json) 和 [原始数组](artifacts/agentview/frames.npz)。`capture_alignment.py` 可复现，在宿主机运行下列命令会借用现有容器的 `pyrealsense2`。输出文件都在宿主机。

```bash
docker exec -i franka_ros2 /usr/bin/python3 - --serial 141722075957 --fps 60 \
  < /home/ubuntu/realsim/capture_alignment.py \
  > /home/ubuntu/realsim/artifacts/agentview-recapture.zip
```

[librealsense 许可](https://github.com/realsenseai/librealsense/blob/v2.55.1/LICENSE) · [RealSense ROS 许可](https://github.com/realsenseai/realsense-ros/blob/4.55.1/LICENSE) · [D400 固件](https://dev.realsenseai.com/docs/firmware-releases-d400/)

## RGB 路径的位置和位姿

托盘的 **3D 位置**是 `(x, y, z)`，单位是米。托盘的 **6D 位姿**还包含三维朝向，ROS 用四元数 `(qx, qy, qz, qw)` 表示。只需要确定一个落点时，用 3D 位置即可。托盘平放、夹爪还需要沿托盘边转动时，通常用 `x, y, z + yaw`。托盘会倾斜，或需要对准完整姿态时，用 6D。

## 先在真实相机上取一个 3D 点

在 VS Code 的 `franka_ros2` 容器里，使用第一个终端启动现有相机脚本。相机已启动时直接用第二个终端。

```bash
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
cd /ros2_ws/src
./camera.sh
```

在宿主机终端启动定位节点。当前容器使用主机网络，节点默认订阅 `agentview`，所需的 ROS 2 和 OpenCV 在宿主机已有。

```bash
source /opt/ros/humble/setup.zsh
/usr/bin/python3 /home/ubuntu/realsim/tray_pose.py
```

在 RGB 窗口点击托盘上要测量的位置，避开边缘。终端会打印结果，`Esc` 退出。要从 ROS 2 读取结果，可提前在另一个已加载 ROS 环境的终端运行：

```bash
ros2 topic echo /tray_pose/point geometry_msgs/msg/PointStamped
```

无图形界面时，可指定测试像素并连续发布，下面以当前 `640×480` 图像的中心附近为例。

```bash
/usr/bin/python3 /home/ubuntu/realsim/tray_pose.py --ros-args \
  -p show_image:=false -p 'pixel:=[320,240]'
```

RGB 给出像素 `(u,v)`，对齐到 RGB 的深度图给出该处的 `Z`。程序用该像素周围 `5×5` 的有效深度中位数，并根据彩色相机内参和畸变参数计算相机光学坐标。对去畸变的像素，计算式为 `X=(u-cx)Z/fx`、`Y=(v-cy)Z/fy`。光学坐标的 `+X` 向右、`+Y` 向下、`+Z` 朝相机前方。点击测得的是可见表面上的指定点。 [RealSense ROS 深度对齐](https://github.com/realsenseai/realsense-ros#post-processing-filters) · [CameraInfo](https://github.com/ros2/common_interfaces/blob/humble/sensor_msgs/msg/CameraInfo.msg) · [ROS 深度单位 REP 118](https://github.com/ros-infrastructure/rep/blob/master/rep-0118.rst)

## 自动输出托盘 6D 位姿

打印 [ArUco 标签](aruco_4x4_50_id0.png)，保留周围白边，把它平贴在托盘上并沿托盘边对齐。如果希望位置对应托盘中心，把标签中心贴在选定的托盘中心。用尺测量标签黑色方框的外边长，下面以 **60 mm** 为例。切换前先退出前面的点击节点。

```bash
/usr/bin/python3 /home/ubuntu/realsim/tray_pose.py --ros-args \
  -p mode:=aruco -p marker_id:=0 -p marker_size_m:=0.06
```

节点用 RGB 中的标签四角和实测边长计算朝向，再用对齐深度修正标签中心的平移。输出原点是标签平面中心，`+X` 沿标签右边方向、`+Y` 朝标签顶部、`+Z` 垂直纸面向外。标签遮挡、深度无效或深度与标签大小估出的距离差异过大时，该帧跳过。 [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) · [OpenCV PnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

```bash
ros2 topic echo /tray_pose/pose geometry_msgs/msg/PoseStamped
```

## 转到 Franka 基座坐标

`agentview` 的输出使用 `agentview_color_optical_frame`。将点或位姿变换到 FR3 基座需要一条真实标定的 TF 链。外置固定相机需要基座到相机的外参。腕部相机需要法兰到相机的手眼外参，以及机器人发布的基座到法兰 TF。如果标定用的是相机 `link` 坐标，保留 RealSense 自带的 `link` 到光学坐标变换。

```bash
ros2 run tf2_ros tf2_echo fr3_link0 agentview_color_optical_frame
```

TF 确认可用后，在原定位命令末尾加 `-p target_frame:=fr3_link0`。节点按采图时间查 TF，并额外发布 `/tray_pose/point_in_target` 和 ArUco 模式下的 `/tray_pose/pose_in_target`。如果机器人 URDF 配置了前缀，使用 TF 中实际的基座帧名。 [ROS 2 tf2 查询接口](https://github.com/ros2/geometry2/blob/humble/tf2_ros_py/tf2_ros/buffer_interface.py)

## 在仿真里复用

把仿真 RGB-D 的 ROS 2 相机话题接入同一个节点。下面的 `/sim/...` 是示例话题名，替换为仿真桥实际发布的名字。如果 RGB 和深度来自不同的光学视点，先用相机内外参完成深度对齐。节点需要同尺寸、同 RGB 光学帧、带近似同步时间戳的 RGB、深度和 `CameraInfo`。深度支持 `32FC1`（米）和 `16UC1`（毫米）。6D 模式下，把同一张标签作为托盘贴图并设成同样的物理大小。

```bash
/usr/bin/python3 /home/ubuntu/realsim/tray_pose.py --ros-args \
  -p rgb_topic:=/sim/camera/color/image_raw \
  -p depth_topic:=/sim/camera/aligned_depth/image_raw \
  -p info_topic:=/sim/camera/color/camera_info \
  -p use_sim_time:=true
```

`use_sim_time:=true` 适用于仿真桥发布 `/clock` 时。需要对比仿真与实物的基座坐标时，两边都用 `target_frame` 指定对应的基座，并在各自的 TF 树中提供相机外参。
