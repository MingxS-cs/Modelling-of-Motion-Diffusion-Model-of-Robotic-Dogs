import pybullet as p
import pybullet_data
import numpy as np
import time
import random
#from mpc import mpc_controller
#from mpc import Ts

###############################################################################
# 关节映射（与你之前的一致）
###############################################################################
CONTROL_JOINTS = {
    "FL_hip": 2, "FL_thigh": 3, "FL_calf": 4,
    "FR_hip": 11, "FR_thigh": 12, "FR_calf": 13,
    "RL_hip": 20, "RL_thigh": 21, "RL_calf": 22,
    "RR_hip": 29, "RR_thigh": 30, "RR_calf": 31,
}

JOINT_ORDER = [
    "FL_hip", "FL_thigh", "FL_calf",
    "FR_hip", "FR_thigh", "FR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
]

###############################################################################
# IK -> URDF 角度转换
###############################################################################
# 说明：
#   - ik_angles: 你的 IK 求出的 12 个关节角（弧度）
#   - URDF 中 hip/thigh/calf 的轴分别是 X, Y, Y，且 parent_frame_ori = identity
#   - 根据 Go2 的零姿态，大腿/小腿需要一个固定的零点偏移；
#     下面 OFFSETS 是一个经验初值，你可以微调：
#       thigh_offset ≈ -90°，calf_offset ≈ +90°
#   - SIGN 可以用来翻转某些关节的方向（如果你发现某条腿弯反了，就改成 -1）
###############################################################################

# 每个关节的符号；默认都为 1（方向不翻转）
ANGLE_SIGN = np.array([
    1, -1, 1,   # FL_hip,  FL_thigh,  FL_calf
    1, -1, 1,   # FR
    1, -1, 1,   # RL
    1, -1, 1    # RR
], dtype=float)

rng = np.random.default_rng(0)


a = 0.05

# 每个关节的零点偏移（URDF零点相对IK零点的偏移，单位：弧度）
# 形状也是 (12,)；这里假设四条腿的 offset 相同
thigh_offset = 1.57 
calf_offset  =  -3.5 
hip_offset   =  -3.14 

OFFSETS_PER_LEG = np.array([hip_offset, thigh_offset, calf_offset], dtype=float)
ANGLE_OFFSET = np.tile(OFFSETS_PER_LEG, 4)   # (12,)


def ik_to_urdf_angles(ik_angles_flat):
    """
    ik_angles_flat: shape (12,) — 每一帧的 IK 角度（顺序与 JOINT_ORDER 一致）
    return urdf_angles_flat: shape (12,)
    """
    ik_angles_flat = np.asarray(ik_angles_flat, dtype=float)
    assert ik_angles_flat.shape == (12,)

    # 先乘符号，再加 offset
    urdf_angles = ANGLE_SIGN * ik_angles_flat + ANGLE_OFFSET
    return urdf_angles


###############################################################################
# 控制函数
###############################################################################

x = np.zeros((12, 2))     # per joint [theta, omega]
u_prev = np.zeros(12)


def apply_joint_angles(robot_id, angles_flat):
    """
    angles_flat: (12,) — 已经转换到 URDF 坐标系的角度
    """
    global x,u_prev
    motor_joints = [CONTROL_JOINTS[name] for name in JOINT_ORDER]
    #print("Motor joints:", motor_joints)
    for jname, angle in zip(JOINT_ORDER, angles_flat):
        angle = angle+ rng.uniform(low=-0.001, high=0.001)
        jid = CONTROL_JOINTS[jname]
        force = 600
        #print(angle)
        if jid in [2, 11,20,29]:
            angle *= 1
        '''
        if jid == 3:
            angle = angles_flat[10]
        if jid == 4:
            angle = angles_flat[11]
        if jid == 12:
            angle = angles_flat[7]
        if jid == 13:
            angle = angles_flat[8]
        '''
        if jid in [4,13,22,31]:
            angle *= 1
        if jid in [3,12,21,30]:
            angle *= 1
        
        '''
        js = p.getJointStates(robot_id, motor_joints)
        for i in range(12):

            theta = js[i][0]
            omega = js[i][1]

            x[i] = [theta, omega]

        # compute MPC torque
            try:
                tau = mpc_controller(
                x0=x[i],
                theta_ref=angle,
                u_prev=u_prev[i]
                )
            except:
                print("failed")
                print(x[i])
                print(angle)
                print(u_prev[i])
        

            u_prev[i] = tau  # save for next step
            
            p.setJointMotorControl2(
            robot_id, 
            11, 
            controlMode=p.TORQUE_CONTROL, 
            force=u_prev[i]*1000
            )
        
        '''
        p.setJointMotorControl2(
            robot_id,
            jid,
            p.POSITION_CONTROL,
            targetPosition=angle,
            force=force
        )
        


def play_motion(robot_id,
                ik_angle_seq,
                source_fps=60.0,
                sim_fps=240.0,
                speed_scale=1.0,
                loop=False):
    """
    robot_id: PyBullet 机器人 ID
    ik_angle_seq: shape (T,12) 的 IK 角度序列
    source_fps:  原始数据帧率（你在 matplotlib 动画里用的是 60，就填 60）
    sim_fps:     PyBullet 仿真帧率（一般选 240）
    speed_scale: 播放速度，1.0 = 原速，2.0 = 2 倍速，0.5 = 0.5 倍速
    loop:        是否循环播放
    """
    t = 0
    ik_angle_seq = np.asarray(ik_angle_seq, dtype=float)
    T = ik_angle_seq.shape[0]
    assert ik_angle_seq.shape[1] == 12

    dt_sim = 1.0 / sim_fps
    # 每两帧之间插入多少个仿真步
    steps_per_frame = max(1, int(sim_fps / (source_fps * speed_scale)))

    print(f"T = {T}, steps_per_frame = {steps_per_frame}, "
          f"约播放时长 = {T / source_fps / speed_scale:.2f}s")

    # 初始化姿态：先把机器人摆到第一帧
    first_urdf = ik_to_urdf_angles(ik_angle_seq[0])
    apply_joint_angles(robot_id, first_urdf)
    for _ in range(30):  # 给一点时间让姿态稳定
        p.stepSimulation()
        time.sleep(dt_sim)

    # 播放循环
    while True:
        for i in range(T - 1):
            update_camera_follow(robot_id)
            ik_a = ik_angle_seq[i]
            ik_b = ik_angle_seq[i + 1]

            # 在 ik_a 和 ik_b 之间做线性插值（让运动更平滑）
            for s in range(steps_per_frame):
                alpha = s / float(steps_per_frame)
                ik_interp = (1.0 - alpha) * ik_a + alpha * ik_b
                urdf_angles = ik_to_urdf_angles(ik_interp)

                apply_joint_angles(robot_id, urdf_angles)
                p.stepSimulation()
                time.sleep(dt_sim/speed_scale/2)
                t+=dt_sim
                print("t:"+str(t))

        if t>=10:
            a=p.getBasePositionAndOrientation(robot_id)
            print(a[0][0:2])
            with open('data.txt','a') as f:
                f.write(f"{str(a[0][0])},{str(a[0][1])}")
                f.write('\n')
            break
        if not loop:
            break
        
# 相机参数（可按需调整）
CAMERA_DISTANCE = 3.0
CAMERA_YAW = 50
CAMERA_PITCH = -30
CAMERA_OFFSET_Z = 0.3  # 稍微抬高目标点

def update_camera_follow(body_id):
    pos, _ = p.getBasePositionAndOrientation(body_id)

    target = [
        pos[0],
        pos[1],
        pos[2] + CAMERA_OFFSET_Z
    ]

    p.resetDebugVisualizerCamera(
        cameraDistance=CAMERA_DISTANCE,
        cameraYaw=CAMERA_YAW,
        cameraPitch=CAMERA_PITCH,
        cameraTargetPosition=target
    )


###############################################################################
# 主程序入口
###############################################################################

if __name__ == "__main__":
    while True:
        # 1) 读取你前面保存的 joint_angles.npy（IK 结果）
        joint_angles = np.load("angles_output.npy")   # shape: (T,12)
        joint_angles = joint_angles.reshape(-1, 12)
        print("Loaded IK joint angles:", joint_angles.shape)

        # 2) 连接 PyBullet
        p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -10)
        plane = p.loadURDF("plane.urdf")
        '''
        p.changeDynamics(plane, -1,
                        lateralFriction=1 ,
                        rollingFriction=1,
                        spinningFriction=1,
                        contactStiffness=50000,
                        contactDamping=5000)
        
    '''
        # 3) 加载 Go2 URDF
        robot_id = p.loadURDF(
            "go2_description.urdf",
            [0, 0, 0.45],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=False
        )

        time.sleep(1.0)

        # 4) 播放（你可以调整 source_fps / sim_fps / speed_scale）
        SOURCE_FPS = 60.0   # 取你原始 motion 的帧率
        SIM_FPS    = 60.0
        SPEED      = 8.0    # 1.0=原速，2.0=两倍速，0.5=慢放

        play_motion(robot_id,
                    ik_angle_seq=joint_angles,
                    source_fps=SOURCE_FPS,
                    sim_fps=SIM_FPS,
                    speed_scale=SPEED,
                    loop=True)
        p.disconnect()

    print("Motion finished. Holding final pose...")

    while True:
        p.stepSimulation()
        time.sleep(1.0 / SIM_FPS)
