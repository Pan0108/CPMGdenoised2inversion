import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 0. 全局配置 (Config)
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
        "train_samples": 15000,
        "val_samples": 200,
        "snr_min": 30,
        "snr_max": 80
    },
    "training": {
        "batch_size": 128,
        "epochs": 3000,
        "learning_rate": 0.0002,
        "seed": 42
    }
}
"""

# ==========================================
# 1. 类定义 (Simulator, Model, Loss)
# ==========================================

class NMRSimulator:
    def __init__(self, config, device):
        self.p = config['physics']
        self.time_axis = np.linspace(self.p['te'], self.p['n_echoes'] * self.p['te'], self.p['n_echoes'])
        self.t2_axis = np.logspace(np.log10(self.p['t2_min']), np.log10(self.p['t2_max']), self.p['n_t2_bins'])
        self.K = np.exp(-np.outer(self.time_axis, 1.0/self.t2_axis))
        self.K_tensor = torch.FloatTensor(self.K).to(device)

    def generate_random_spectrum(self, n_samples):
        spectra = np.zeros((n_samples, self.p['n_t2_bins']))
        
        def gaussian_peak(x, center, width, amp):
            """高斯分布峰"""
            return amp * np.exp(-0.5 * ((x - center) / width)**2)
        
        def lorentzian_peak(x, center, width, amp):
            """洛伦兹分布峰"""
            return amp * (width**2) / ((x - center)**2 + width**2)
        
        def voigt_peak(x, center, width, amp):
            """Voigt分布峰（高斯和洛伦兹的近似卷积）"""
            # 使用简化的Voigt近似
            gauss = gaussian_peak(x, center, width, amp)
            lorentz = lorentzian_peak(x, center, width, amp)
            return 0.5 * (gauss + lorentz)
        
        peak_functions = [gaussian_peak, lorentzian_peak, voigt_peak]
        
        for i in range(n_samples):
            n_peaks = np.random.randint(1, 5) 
            for _ in range(n_peaks):
                center_idx = np.random.randint(5, self.p['n_t2_bins']-5)
                width = np.random.uniform(3.0, 10.0)
                amp = np.random.uniform(1.0, 10.0)
                x = np.arange(self.p['n_t2_bins'])
                
                # 随机选择峰形
                peak_func = np.random.choice(peak_functions)
                peak = peak_func(x, center_idx, width, amp)
                spectra[i] += peak
        return spectra

    def forward_project_and_add_noise(self, spectra, snr_range):
        clean_decays = spectra @ self.K.T 
        noisy_decays = np.zeros_like(clean_decays)
        
        def add_gaussian_noise(signal, snr):
            """添加高斯噪声"""
            signal_power = np.max(signal)
            noise_std = signal_power / snr
            noise = np.random.normal(0, noise_std, size=signal.shape)
            return signal + noise
        
        for i in range(len(clean_decays)):
            signal = clean_decays[i]
            snr = np.random.uniform(snr_range[0], snr_range[1])
            
            # 只使用高斯噪声
            noisy_decays[i] = add_gaussian_noise(signal, snr)
        return clean_decays, noisy_decays

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # shortcut 连接，处理通道数和步长变化
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0),
                nn.BatchNorm1d(out_channels)
            )
    
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class CPMGInversionCNN(nn.Module):
    def __init__(self, n_echoes, n_bins):
        super(CPMGInversionCNN, self).__init__()
        # 初始卷积层
        self.initial = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        
        # 残差块
        self.resblock1 = ResidualBlock(32, 64, kernel_size=5, stride=2, padding=2)
        self.resblock2 = ResidualBlock(64, 128, kernel_size=3, stride=2, padding=1)
        self.resblock3 = ResidualBlock(128, 256, kernel_size=3, stride=2, padding=1)
        
        # 自适应池化层，确保固定输出大小
        self.adaptive_pool = nn.AdaptiveAvgPool1d(64)
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 64, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, n_bins),
            nn.Softplus()
        )

    def forward(self, x):
        x = self.initial(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.adaptive_pool(x)
        x = self.fc(x)
        return x

class SmoothPhysicsLoss(nn.Module):
    def __init__(self, kernel_matrix, alpha=1.0, beta=1.0, gamma=0.1):
        super(SmoothPhysicsLoss, self).__init__()
        self.K = kernel_matrix
        
        # 1. 谱拟合：使用 L1 Loss，促进稀疏性和抗异常值
        self.criterion_spec = nn.L1Loss()
        
        # 2. 重建拟合：使用 MSE，因为噪声通常是高斯的，MSE最符合物理统计规律
        self.criterion_recon = nn.MSELoss()
        
        self.alpha = alpha  
        self.beta = beta    
        self.gamma = gamma  

    def forward(self, pred_spectrum, target_spectrum, input_decay):
        # --- Part 0: Non-negativity Constraint ---
        # 确保预测谱非负，符合物理规律
        pred_spectrum = torch.clamp(pred_spectrum, min=0.0)
        
        # --- Part 1: Spectrum Loss (L1) ---
        loss_spec = self.criterion_spec(pred_spectrum, target_spectrum)
        
        # --- Part 2: Reconstruction Loss (MSE) ---
        # 物理一致性：Decay = Spectrum * K^T
        recon_decay = pred_spectrum @ self.K.t()
        loss_recon = self.criterion_recon(recon_decay, input_decay.squeeze(1))
        
        # --- Part 3: Smoothness Loss (L1 / Total Variation) ---
        # 改用绝对值差分。这允许"尖峰"存在，但抑制"震荡"
        diff = torch.abs(pred_spectrum[:, 1:] - pred_spectrum[:, :-1])
        loss_smooth = torch.mean(diff)
        
        total_loss = self.alpha * loss_spec + self.beta * loss_recon + self.gamma * loss_smooth
        return total_loss, loss_spec.item(), loss_recon.item(), loss_smooth.item()
# ==========================================
# 2. 功能函数 (数据、训练、评估)
# ==========================================

def prepare_data(sim, cfg, device):
    """生成、添加噪声、归一化并封装数据"""
    print("正在生成仿真数据...")
    
    # 1. 生成数据
    train_spectra_raw = sim.generate_random_spectrum(cfg['simulation']['train_samples'])
    _, train_decays_noisy = sim.forward_project_and_add_noise(train_spectra_raw, (cfg['simulation']['snr_min'], cfg['simulation']['snr_max']))

    val_spectra_raw = sim.generate_random_spectrum(cfg['simulation']['val_samples'])
    _, val_decays_noisy = sim.forward_project_and_add_noise(val_spectra_raw, (30, 30))

    # 2. 归一化 (使用Max Scaling)
    train_scale = np.max(train_decays_noisy, axis=1, keepdims=True) + 1e-6
    val_scale = np.max(val_decays_noisy, axis=1, keepdims=True) + 1e-6

    X_train = train_decays_noisy / train_scale
    y_train = train_spectra_raw / train_scale
    X_val = val_decays_noisy / val_scale
    y_val = val_spectra_raw / val_scale

    # 3. 转换为 Tensor (CNN [N, 1, Length])
    X_train_t = torch.FloatTensor(X_train).unsqueeze(1).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).unsqueeze(1).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=cfg['training']['batch_size'], shuffle=True)
    
    # 返回数据加载器和验证集相关的原始数据(用于后续可视化反归一化)
    return train_loader, X_val_t, y_val_t, val_scale, X_val

def run_training(model, train_loader, criterion, optimizer, scheduler, epochs, save_dir, patience=50, resume=False):
    """执行模型训练循环"""
    loss_history = []
    best_loss = float('inf')
    model_save_path = os.path.join(save_dir, "best_model.pth")
    training_state_path = os.path.join(save_dir, "training_state.pth")
    early_stop_counter = 0
    start_epoch = 0

    # 加载训练状态（如果需要）
    if resume and os.path.exists(training_state_path):
        print(f"从断点加载训练状态: {training_state_path}")
        state = torch.load(training_state_path)
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        start_epoch = state['epoch'] + 1
        loss_history = state['loss_history']
        best_loss = state['best_loss']
        early_stop_counter = state['early_stop_counter']
        print(f"继续从第 {start_epoch} 个epoch开始训练")
    else:
        print(f"开始训练 (Epochs: {epochs})...")

    for epoch in range(start_epoch, epochs):
        model.train()
        running_stats = {'loss': 0.0, 'sp': 0.0, 'rc': 0.0, 'sm': 0.0}
        
        for x, y in train_loader:
            optimizer.zero_grad()
            pred_spec = model(x)
            loss, l_sp, l_rc, l_sm = criterion(pred_spec, y, x)
            loss.backward()
            optimizer.step()
            
            running_stats['loss'] += loss.item()
            running_stats['sp'] += l_sp
            running_stats['rc'] += l_rc
            running_stats['sm'] += l_sm
            
        # 计算平均值
        avg_stats = {k: v / len(train_loader) for k, v in running_stats.items()}
        loss_history.append(avg_stats['loss'])
        
        # 调度器步进：对于ReduceLROnPlateau，需要传入当前loss
        scheduler.step(avg_stats['loss'])
        
        # 保存最佳模型
        if avg_stats['loss'] < best_loss:
            best_loss = avg_stats['loss']
            torch.save(model.state_dict(), model_save_path)
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            
        # 早停检查
        if early_stop_counter >= patience:
            print(f"早停机制触发，在第{epoch+1}轮停止训练")
            break

        # 打印日志
        if (epoch+1) % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{epochs}: "
                  f"Total={avg_stats['loss']:.6f} | "
                  f"Spec={avg_stats['sp']:.6f} | "
                  f"Recon={avg_stats['rc']:.6f} | "
                  f"Smooth={avg_stats['sm']:.6f} | "
                  f"LR={current_lr:.7f}")
        
        # 每100个epoch保存一次训练状态
        if (epoch+1) % 100 == 0:
            training_state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss_history': loss_history,
                'best_loss': best_loss,
                'early_stop_counter': early_stop_counter
            }
            torch.save(training_state, training_state_path)
            print(f"训练状态已保存至: {training_state_path}")
    
    # 训练结束时保存最终状态
    training_state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss_history': loss_history,
        'best_loss': best_loss,
        'early_stop_counter': early_stop_counter
    }
    torch.save(training_state, training_state_path)
    print(f"最终训练状态已保存至: {training_state_path}")
    print(f"训练结束。最佳模型已保存至: {model_save_path}")
    return loss_history

def evaluate_and_visualize(model, sim, X_val_t, y_val_t, val_scale, X_val_norm_numpy, loss_history, save_dir):
    """加载最佳模型，评估并绘图"""
    print("正在进行模型验证与可视化...")
    model_path = os.path.join(save_dir, "best_model.pth")
    if not os.path.exists(model_path):
        print("未找到模型文件，跳过评估。")
        return

    # 加载模型
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    with torch.no_grad():
        # 推理
        pred_norm = model(X_val_t)
        # 物理反演验证 (Normalized Domain)
        recon_norm = pred_norm @ sim.K_tensor.t()
        
        # 反归一化 (恢复物理量级)
        val_scale_cpu = torch.FloatTensor(val_scale)
        pred_raw = pred_norm.cpu() * val_scale_cpu
        y_val_raw = y_val_t.cpu() * val_scale_cpu
    
    # --- 评估指标计算 --- 
    def calculate_peak_metrics(true_spectrum, pred_spectrum, t2_axis):
        """计算谱峰相关指标"""
        from scipy.signal import find_peaks
        
        # 寻找峰值
        true_peaks, _ = find_peaks(true_spectrum, height=0.1*np.max(true_spectrum))
        pred_peaks, _ = find_peaks(pred_spectrum, height=0.1*np.max(pred_spectrum))
        
        # 计算相关系数
        corr_coef = np.corrcoef(true_spectrum, pred_spectrum)[0, 1]
        
        # 计算面积误差
        true_area = np.sum(true_spectrum)
        pred_area = np.sum(pred_spectrum)
        area_error = abs((pred_area - true_area) / true_area) * 100
        
        # 计算谱峰位置误差
        if len(true_peaks) > 0 and len(pred_peaks) > 0:
            # 更智能的峰值匹配：计算每个真实峰与最近预测峰的距离
            peak_pos_errors = []
            for true_peak in true_peaks:
                true_t2 = t2_axis[true_peak]
                # 找到最近的预测峰
                min_error = float('inf')
                for pred_peak in pred_peaks:
                    pred_t2 = t2_axis[pred_peak]
                    error = abs((pred_t2 - true_t2) / true_t2) * 100
                    if error < min_error:
                        min_error = error
                peak_pos_errors.append(min_error)
            peak_pos_error = np.mean(peak_pos_errors)
        else:
            peak_pos_error = np.nan
        
        return {
            'corr_coef': corr_coef,
            'area_error': area_error,
            'peak_pos_error': peak_pos_error,
            'true_peak_count': len(true_peaks),
            'pred_peak_count': len(pred_peaks)
        }
    
    # 计算所有样本的指标
    metrics = []
    for i in range(len(pred_raw)):
        metric = calculate_peak_metrics(y_val_raw[i].numpy(), pred_raw[i].numpy(), sim.t2_axis)
        metrics.append(metric)
    
    # 计算平均指标
    avg_corr = np.mean([m['corr_coef'] for m in metrics if not np.isnan(m['corr_coef'])])
    avg_area_error = np.mean([m['area_error'] for m in metrics if not np.isnan(m['area_error'])])
    avg_peak_pos_error = np.mean([m['peak_pos_error'] for m in metrics if not np.isnan(m['peak_pos_error'])])
    
    print(f"\n=== 模型评估指标 ===")
    print(f"平均相关系数: {avg_corr:.4f}")
    print(f"平均面积误差: {avg_area_error:.2f}%")
    print(f"平均谱峰位置误差: {avg_peak_pos_error:.2f}%")
    
    # --- 绘图逻辑 ---
    idx = 1 # 选择第0个样本进行展示
    fig, axs = plt.subplots(3, 2, figsize=(14, 12))
    plt.subplots_adjust(hspace=0.4, wspace=0.3)

    # 1. 训练 Loss 曲线
    axs[0,0].plot(loss_history)
    axs[0,0].set_title("Training Loss Curve")
    axs[0,0].set_yscale('log')
    axs[0,0].set_xlabel('Epoch')
    axs[0,0].set_ylabel('Loss')
    axs[0,0].grid(True)

    # 2. T2 谱对比
    axs[0,1].semilogx(sim.t2_axis, y_val_raw[idx], 'k-', lw=2, label='Ground Truth')
    axs[0,1].semilogx(sim.t2_axis, pred_raw[idx], 'r--', lw=2, label='CNN Prediction')
    axs[0,1].set_title(f"T2 Spectrum (Sample {idx})\nArea Err: {metrics[idx]['area_error']:.2f}%, Corr: {metrics[idx]['corr_coef']:.4f}")
    axs[0,1].set_xlabel('T2 Relaxation Time (ms)')
    axs[0,1].set_ylabel('Amplitude')
    axs[0,1].legend()
    axs[0,1].grid(True, which="both")

    # 3. CPMG 衰减曲线拟合 (归一化域)
    axs[1,0].plot(sim.time_axis, X_val_norm_numpy[idx], 'gray', alpha=0.5, label='Noisy Input (Norm)')
    axs[1,0].plot(sim.time_axis, recon_norm[idx].cpu(), 'b-', lw=1.5, label='Recon from Pred')
    axs[1,0].set_title("CPMG Fit Check (Normalized)")
    axs[1,0].set_xlabel('Time (ms)')
    axs[1,0].set_ylabel('Amplitude')
    axs[1,0].legend()
    axs[1,0].grid(True)

    # 4. 孔隙度/总幅度相关性
    true_sum = torch.sum(y_val_raw, 1)
    pred_sum = torch.sum(pred_raw, 1)
    axs[1,1].scatter(true_sum, pred_sum, c='g', alpha=0.6, edgecolors='k')
    min_val = min(true_sum.min(), pred_sum.min())
    max_val = max(true_sum.max(), pred_sum.max())
    axs[1,1].plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Ideal 1:1')
    axs[1,1].set_title(f"Total Amplitude Correlation\nCorr: {np.corrcoef(true_sum, pred_sum)[0,1]:.4f}")
    axs[1,1].set_xlabel("True Amplitude Sum")
    axs[1,1].set_ylabel("Predicted Amplitude Sum")
    axs[1,1].legend()
    axs[1,1].grid(True)
    
    # 5. Evaluation Metrics Summary
    axs[2,0].axis('off')
    metrics_text = f"""=== Model Evaluation Metrics ===\n"""
    metrics_text += f"Average Correlation: {avg_corr:.4f}\n"
    metrics_text += f"Average Area Error: {avg_area_error:.2f}%\n"
    metrics_text += f"Average Peak Position Error: {avg_peak_pos_error:.2f}%\n\n"
    metrics_text += f"Sample {idx} Metrics:\n"
    metrics_text += f"Correlation: {metrics[idx]['corr_coef']:.4f}\n"
    metrics_text += f"Area Error: {metrics[idx]['area_error']:.2f}%\n"
    metrics_text += f"True Peaks: {metrics[idx]['true_peak_count']}\n"
    metrics_text += f"Predicted Peaks: {metrics[idx]['pred_peak_count']}\n"
    if not np.isnan(metrics[idx]['peak_pos_error']):
        metrics_text += f"Peak Position Error: {metrics[idx]['peak_pos_error']:.2f}%\n"
    axs[2,0].text(0.1, 0.5, metrics_text, fontsize=10, verticalalignment='center')
    
    # 6. Area Error Distribution Across Samples
    area_errors = [m['area_error'] for m in metrics]
    axs[2,1].hist(area_errors, bins=20, alpha=0.7, color='b')
    axs[2,1].axvline(avg_area_error, color='r', linestyle='--', label=f'Avg: {avg_area_error:.2f}%')
    axs[2,1].set_title('Area Error Distribution')
    axs[2,1].set_xlabel('Area Error (%)')
    axs[2,1].set_ylabel('Number of Samples')
    axs[2,1].legend()
    axs[2,1].grid(True)

    # 保存与显示
    plot_save_path = os.path.join(save_dir, "inversion_result.png")
    plt.savefig(plot_save_path, dpi=300, bbox_inches='tight')
    print(f"可视化结果已保存至: {os.path.abspath(plot_save_path)}")
    plt.show()

# ==========================================
# 3. 主程序入口
# ==========================================
if __name__ == "__main__":
    # --- 环境设置 ---
    cfg = json.loads(config_json)
    torch.manual_seed(cfg['training']['seed'])
    np.random.seed(cfg['training']['seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # 创建结果保存目录
    save_dir = "training_results"
    os.makedirs(save_dir, exist_ok=True)

    # --- 初始化 ---
    sim = NMRSimulator(cfg, device)
    
    # --- 数据准备 ---
    train_loader, X_val_t, y_val_t, val_scale, X_val_numpy = prepare_data(sim, cfg, device)

    # --- 模型构建 ---
    model = CPMGInversionCNN(cfg['physics']['n_echoes'], cfg['physics']['n_t2_bins']).to(device)
    
    # 强监督权重配置: 大幅提高谱拟合权重，进一步优化T2谱图
    criterion = SmoothPhysicsLoss(sim.K_tensor, alpha=400.0, beta=2.0, gamma=0.3)
    
    # 优化器：AdamW
    optimizer = optim.AdamW(model.parameters(), lr=cfg['training']['learning_rate'], weight_decay=1e-5)
    
    # 学习率调度器：平台学习率策略，每20个epoch检查一次loss，没有下降则学习率减半
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, verbose=True,
        threshold=1e-4, threshold_mode='rel', cooldown=0, min_lr=1e-7, eps=1e-08
    )

    # --- 执行训练 ---
    # 断点续训支持：如果存在训练状态文件，询问是否继续训练
    resume = False
    training_state_path = os.path.join(save_dir, "training_state.pth")
    if os.path.exists(training_state_path):
        print(f"检测到训练状态文件: {training_state_path}")
        resume_input = input("是否从断点继续训练？(y/n): ")
        if resume_input.lower() == 'y':
            resume = True
    
    loss_history = run_training(
        model, train_loader, criterion, optimizer, scheduler, 
        cfg['training']['epochs'], save_dir, resume=resume
    )

    # --- 评估与可视化 ---
    evaluate_and_visualize(
        model, sim, X_val_t, y_val_t, val_scale, X_val_numpy, loss_history, save_dir
    )