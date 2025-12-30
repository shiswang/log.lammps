import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def plot_md_monitor_advanced(logfile, vars_to_plot=['TotEng', 'Fmax', 'Temp'],
                             start_step=None, end_step=None, window=50):
    """
    logfile: log.lammps 路径
    vars_to_plot: 需要监控的变量列表
    start_step: 开始步数 (None 表示从头开始)
    end_step: 结束步数 (None 表示直到最后)
    window: 滑动平均窗口
    """
    # 1. 鲁棒解析数据
    data, header = [], None
    try:
        with open(logfile, 'r') as f:
            capture = False
            for line in f:
                parts = line.split()
                if 'Step' in parts and 'PotEng' in parts:
                    header = parts
                    capture = True
                    continue
                if capture:
                    if not parts or "Loop" in parts[0] or "Performance" in parts[0]:
                        capture = False
                        continue
                    if len(parts) == len(header) and parts[0].replace('.', '', 1).isdigit():  # 兼容科学计数法第一位
                        data.append(parts)
    except FileNotFoundError:
        print(f"错误：找不到文件 {logfile}")
        return

    df = pd.DataFrame(data, columns=header).apply(pd.to_numeric)

    # 2. --- 步数筛选开关 ---
    initial_count = len(df)
    if start_step is not None:
        df = df[df['Step'] >= start_step]
    if end_step is not None:
        df = df[df['Step'] <= end_step]

    if df.empty:
        print(f"警告：在区间 [{start_step}, {end_step}] 内没有找到数据！请检查步数范围。")
        return

    print(f"数据加载成功。原始点数: {initial_count}, 筛选后点数: {len(df)}")

    # 3. 绘图逻辑
    n = len(vars_to_plot)
    fig, axes = plt.subplots(n, 1, figsize=(12, 4 * n), sharex=True)
    if n == 1: axes = [axes]

    for i, var in enumerate(vars_to_plot):
        if var not in df.columns:
            print(f"跳过变量 {var}: 未在 log 中找到")
            continue

        ax = axes[i]
        steps = df['Step'].values
        values = df[var].values

        # 计算统计量
        # 滑动平均
        running_avg = pd.Series(values).rolling(window=window, min_periods=1).mean()
        # 累积 RMSE (相对于筛选区间内的均值)
        mean_val = np.mean(values)
        cumulative_rmse = np.sqrt(((values - mean_val) ** 2).cumsum() / np.arange(1, len(values) + 1))

        # 绘图：原始数据
        ax.plot(steps, values, color='gray', alpha=0.2, label='Raw Data', linewidth=0.8)
        # 绘图：滑动平均
        ax.plot(steps, running_avg, color='blue', lw=2, label=f'Trend (Rolling Avg, w={window})')

        # 绘制 RMSE (次坐标轴)
        ax_rmse = ax.twinx()
        ax_rmse.plot(steps, cumulative_rmse, color='red', linestyle='--', alpha=0.6, label='Running RMSE')
        ax_rmse.set_ylabel('RMSE', color='red', fontsize=10)
        ax_rmse.tick_params(axis='y', labelcolor='red')

        # 装饰
        ax.set_ylabel(var, fontsize=12, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.5)

        # 标题显示区间信息
        if i == 0:
            title_suffix = f" (Steps: {steps[0]} - {steps[-1]})"
            ax.set_title(f"Monitoring {var}{title_suffix}", loc='left')
            # 合并图例
            lines, labels = ax.get_legend_handles_labels()
            lines2, labels2 = ax_rmse.get_legend_handles_labels()
            ax.legend(lines + lines2, labels + labels2, loc='upper right', frameon=True, framealpha=0.8)

    axes[-1].set_xlabel('Simulation Step', fontsize=12)
    plt.tight_layout()

    save_name = f"md_monitor_{start_step or 'start'}_to_{end_step or 'end'}.png"
    plt.savefig(save_name, dpi=300)
    print(f"图表已保存为: {save_name}")
    plt.show()


# --- 使用场景示例 ---

# 场景 1: 查看所有数据
# plot_md_monitor_advanced('log.lammps')

# 场景 2: 忽略前 200 步的剧烈波动，看后面的稳定区
# plot_md_monitor_advanced('log.lammps', start_step=200)

# 场景 3: 只观察特定时间段 (比如发生化学反应或相变的区间)
plot_md_monitor_advanced('log.lammps',
                         vars_to_plot=['TotEng', 'Fmax', 'Temp'],
                         start_step=0,
                         end_step=5000,
                         window=20)