import numpy as np
import argparse
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.ticker import MaxNLocator
from matplotlib.animation import PillowWriter  # NEW: 用于保存 GIF

colors_orange = ["#DD5A37", "#D69E00", "#B75A39", "#FF6D00", "#B75A39", "#FF6D00"] 
colors = colors_orange
kinematic_chain_dog = [[0, 1, 2, 3],
                   [0,12,13,24,25,26],
                   [0, 4, 5, 6, 7],
                   [0, 8, 9, 10, 11],
                   [24, 14, 15, 16, 17, 18],
                   [24, 19, 20, 21, 22, 23]]

kinematic_chain_robot = [[0, 1, 2, 3],
                   [4,5,6,7],
                   [8,9,10,11],
                   [12,13,14,15]]

def qinv(q):
    assert q.shape[-1] == 4, 'q must be a tensor of shape (*, 4)'
    mask = np.ones_like(q)
    mask[..., 1:] = -mask[..., 1:]
    return q * mask

def qrot(q, v):
    assert q.shape[-1] == 4
    assert v.shape[-1] == 3
    assert q.shape[:-1] == v.shape[:-1]

    original_shape = list(v.shape)
    # print(q.shape)
    q = q.reshape(-1, 4)
    v = v.reshape(-1, 3)

    qvec = q[:, 1:]
    uv = np.cross(qvec, v, axis=1)
    uuv = np.cross(qvec, uv, axis=1)
    return (v + 2 * (q[:, :1] * uv + uuv)).reshape(original_shape)

def recover_root_rot_pos(data):
    print("data:", data.shape)
    rot_vel = data[..., 0]
    r_rot_ang = np.zeros_like(rot_vel)
    '''Get Y-axis rotation from rotation velocity'''
    r_rot_ang[..., 1:] = rot_vel[..., :-1]
    r_rot_ang = np.cumsum(r_rot_ang, axis=-1)

    r_rot_quat = np.zeros(data.shape[:-1] + (4,))
    r_rot_quat[..., 0] = np.cos(r_rot_ang)
    r_rot_quat[..., 2] = np.sin(r_rot_ang)

    r_pos = np.zeros(data.shape[:-1] + (3,), dtype=np.float64)

    r_pos[1:, [0, 2]] = data[:-1, 1:3]

    '''Add Y-axis rotation to root position'''
    r_pos = qrot(qinv(r_rot_quat), r_pos)

    r_pos = np.cumsum(r_pos, axis=-2)

    r_pos[..., 1] = data[..., 3]
    return r_rot_quat, r_pos


def recover_from_ric(data, joints_num):
    r_rot_quat, r_pos = recover_root_rot_pos(data)
    positions = data[..., 4:(joints_num - 1) * 3 + 4]
    positions = positions.reshape(positions.shape[:-1] + (-1, 3))

    '''Add Y-axis rotation to local joints'''
    expanded_qinv = np.repeat(qinv(r_rot_quat[..., None, :]), positions.shape[-2], axis=-2)
    positions = qrot(expanded_qinv, positions)

    '''Add root XZ to joints'''
    positions[..., 0] += r_pos[..., 0:1]
    positions[..., 2] += r_pos[..., 2:3]

    '''Concate root and joints'''
    positions = np.concatenate([r_pos[:, None, :], positions], axis=-2)

    return positions

def plot_3d_keypoints(data, title, k_chain, fps=60, save_gif=False, gif_path=None):  # NEW: 增加参数
    maxs= data.max(axis=0).max(axis=0)
    mins= data.min(axis=0).min(axis=0)
    print('maxs:', maxs,"mins:", mins)
    ranges=maxs-mins
    ranges_1=ranges/ranges.max()
    frame_number = data.shape[0]

    fig = plt.figure()
    fig.suptitle(title, fontsize=10)
    ax = fig.add_subplot(111, projection='3d')
    ax.grid(b=False)

    sc = ax.scatter([], [], [])
    ax.set_box_aspect([ranges[0], ranges[2], ranges[1]])
    ax.view_init(elev=45, azim=-45)

    ax.set_xlabel('X Axis')
    ax.set_ylabel('Z Axis', labelpad=80)
    ax.set_zlabel('Y Axis')

    ax.tick_params(axis='x', labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    ax.tick_params(axis='z', labelsize=10)
    num = 10

    def update(frame):
        ax.cla()
        ax.xaxis.set_major_locator(MaxNLocator(nbins=int(ranges_1[0] * num)+1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=int(ranges_1[2] * num)+1))
        ax.zaxis.set_major_locator(MaxNLocator(nbins=int(ranges_1[1] * num)+1))

        ax.set_xlim([mins[0], maxs[0]])  
        ax.set_ylim([mins[2], maxs[2]])  
        ax.set_zlim([mins[1], maxs[1]])  

        sc = ax.scatter(data[frame, :, 0], data[frame, :, 2], data[frame, :, 1])
        used_colors = colors
        for i, (chain, color) in enumerate(zip(k_chain, used_colors)):
            linewidth = 1
            ax.plot3D(data[frame, chain, 0],
                      data[frame, chain, 2],
                      data[frame, chain, 1],
                      linewidth=linewidth,
                      color=color)
        return sc,

    ani = FuncAnimation(fig, update, frames=frame_number, interval=1000 / fps)

    # NEW: 保存为 GIF
    if save_gif:
        if gif_path is None:
            # 默认文件名：用标题，空格替换成下划线
            gif_path = f"{title.replace(' ', '_')}.gif"
        print(f"Saving animation to {gif_path} ...")
        writer = PillowWriter(fps=fps)
        ani.save(gif_path, writer=writer)
        print("GIF saved.")

    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--motion_path', type=str, required=True, help='motion path of a robot or a dog')
    parser.add_argument('--mode', default='dog', type=str, required=True, choices=['robot','dog'], help='robot or dog')
    
    # NEW: 是否保存为 GIF
    parser.add_argument('--save_gif', action='store_true',
                        help='if set, save the visualization as a GIF')
    # NEW: GIF 保存路径
    parser.add_argument('--gif_path', type=str, default=None,
                        help='output path for GIF file (e.g. ./out.gif), default: <title>.gif')
    
    args = parser.parse_args()
    
    motion_path = args.motion_path
    mode = args.mode

    data = np.load(motion_path)
    if mode == 'dog':
        data_global = recover_from_ric(data, 27)
        chain = kinematic_chain_dog
        fig_name = 'Dog Motion Sample'
    else:
        data_global = recover_from_ric(data, 16)
        chain = kinematic_chain_robot
        fig_name = 'Robot Motion Sample'  # 顺便给 robot 一个更合适的标题

    plot_3d_keypoints(
        data_global,
        fig_name,
        chain,
        fps=60,
        save_gif=args.save_gif,   # NEW: 传入命令行参数
        gif_path=args.gif_path    # NEW: 传入命令行参数
    )
