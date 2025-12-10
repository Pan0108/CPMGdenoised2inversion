import json
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from CPMG_T2inversion import NMRSimulator,CPMGInversionCNN

# ==========================================
# 0. 配置参数 (需与训练保持一致)
# ==========================================
config_json = """
{
    "physics": {
        "n_echoes": 1000,
        "te": 0.2,
        "t2_min": 0.1,
        "t2_max": 1000.0,
        "n_t2_bins": 64
    },
    "simulation": {
        "val_samples": 3, 
        "snr_min": 50,
        "snr_max": 80
    }
}
"""

# ==========================================
# 2. 推理主流程
# ==========================================

def run_inference():
    # --- 环境设置 ---
    cfg = json.loads(config_json)
    device = torch.device("cpu") # 推理通常不需要GPU，除非批量很大
    print(f"Running inference on: {device}")

    # 检查模型文件
    model_path = os.path.join("training_results", "best_model.pth")
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}。请先运行训练脚本。")
        return

    # --- 初始化 ---
    sim = NMRSimulator(cfg, device)
    
    # 构建模型并加载权重
    model = CPMGInversionCNN(cfg['physics']['n_echoes'], cfg['physics']['n_t2_bins'])
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval() # 重要：切换到评估模式
    print("模型加载成功。")

    # --- 1. 生成测试数据 (Simulation) ---
    # 使用与训练完全相同的方法生成一组新数据
    n_test = cfg['simulation']['val_samples']
    print(f"正在生成 {n_test} 组随机仿真数据进行测试...")
    
    true_spectra = sim.generate_random_spectrum(n_test)
    _, noisy_decays = sim.forward_project_and_add_noise(true_spectra, 
                                                       (cfg['simulation']['snr_min'], 
                                                        cfg['simulation']['snr_max']))
    
    # --- 2. 预处理 (Preprocessing) ---
    # 必须与训练时的归一化逻辑一致：除以最大值
    scales = np.max(noisy_decays, axis=1, keepdims=True)
    scales[scales == 0] = 1e-6 # 安全保护
    
    input_norm = noisy_decays / scales
    
    # 转 Tensor: CNN 需要 [Batch, Channel, Length] -> [N, 1, 1000]
    input_tensor = torch.FloatTensor(input_norm).unsqueeze(1).to(device)
    
    # --- 3. 模型推理 (Inference) ---
    print("正在执行推理...")
    with torch.no_grad():
        # 预测归一化的谱
        pred_norm_tensor = model(input_tensor)
        
        # 物理验证: 用预测谱反算衰减曲线 (在归一化域进行)
        # Decay_norm = Spec_norm * K^T
        recon_decay_norm_tensor = pred_norm_tensor @ sim.K_tensor.t()
        
    # --- 4. 后处理 (Post-processing) ---
    # 将 Tensor 转回 Numpy 并反归一化 (恢复物理量级)
    pred_norm = pred_norm_tensor.numpy()
    recon_decay_norm = recon_decay_norm_tensor.numpy()
    
    # 乘回 Scale
    pred_spectra = pred_norm * scales
    recon_decays = recon_decay_norm * scales
    
    # --- 5. 可视化 (Visualization) ---
    print("生成结果图...")
    plot_inference_results(sim, n_test, noisy_decays, recon_decays, true_spectra, pred_spectra)


def plot_inference_results(sim, n_samples, input_decays, recon_decays, true_spectra, pred_spectra):
    """绘制 Input vs Recon 和 Truth vs Pred 对比图"""
    fig, axs = plt.subplots(n_samples, 2, figsize=(12, 4 * n_samples))
    plt.subplots_adjust(hspace=0.4)
    
    if n_samples == 1:
        axs = axs[np.newaxis, :] # 维度修正

    for i in range(n_samples):
        # 左图：CPMG 拟合效果
        # 展示去噪能力：灰线是含噪输入，蓝线是预测谱反算出的平滑曲线
        axs[i, 0].plot(sim.time_axis, input_decays[i], 'gray', alpha=0.5, label='Noisy Input')
        axs[i, 0].plot(sim.time_axis, recon_decays[i], 'b--', lw=2, label='Fit from Pred')
        axs[i, 0].set_title(f"Sample {i+1}: Decay Fitting")
        axs[i, 0].set_xlabel("Time (ms)")
        axs[i, 0].set_ylabel("Amplitude")
        axs[i, 0].legend()
        axs[i, 0].grid(True, alpha=0.3)

        # 右图：T2 谱反演效果
        # 黑线是真值，红虚线是模型预测
        axs[i, 1].semilogx(sim.t2_axis, true_spectra[i], 'k-', lw=2, label='Ground Truth')
        axs[i, 1].semilogx(sim.t2_axis, pred_spectra[i], 'r--', lw=2, label='Model Prediction')
        
        # 计算面积误差 (孔隙度误差)
        true_area = np.sum(true_spectra[i])
        pred_area = np.sum(pred_spectra[i])
        err_area = abs(pred_area - true_area) / true_area * 100
        
        axs[i, 1].set_title(f"Sample {i+1}: T2 Spectrum (Area Err: {err_area:.2f}%)")
        axs[i, 1].set_xlabel("T2 Relaxation Time (ms)")
        axs[i, 1].set_ylabel("Amplitude")
        axs[i, 1].legend()
        axs[i, 1].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_inference()
