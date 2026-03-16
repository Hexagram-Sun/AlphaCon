import torch
import torch.nn as nn
import torch.nn.functional as F

class DiagnosisEncoder(nn.Module):
    def __init__(self, in_channels=3, seq_len=60, d_q=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        flattened_dim = 64 * (seq_len // 8) 
        
        self.fc = nn.Linear(flattened_dim, d_q)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        x = x.view(x.size(0), -1) 
        q = self.fc(x)            
        return q


class AdviceRetrieval(nn.Module):
    def __init__(self, d_q=128, n_opt=50, tau=0.1):
        super().__init__()
        self.n_opt = n_opt       
        self.tau = tau           
        
        self.M = nn.Parameter(torch.empty(n_opt, d_q))
        nn.init.xavier_uniform_(self.M)
        
        self.V = [
            "Smooth the signal using a time-series moving average.", 
            "Apply cross-sectional rank operators to neutralize market exposure.", 
            "Reduce the reliance on short-term price fluctuations by increasing the lookback window.",
            "Combine with volume data to confirm the price trend.",
            "Use robust operators like Rank instead of raw values to prevent outliers." 
        ]
        self.V = (self.V * 10)[:n_opt]

    def forward(self, q, top_k=2, deterministic=False):
        B = q.size(0)
        assert B == 1, "Currently supports batch size 1 for generation."
        
        q_norm = F.normalize(q, p=2, dim=1)
        M_norm = F.normalize(self.M, p=2, dim=1)
        sim = torch.matmul(q_norm, M_norm.transpose(0, 1)) / self.tau 
        
        probs = F.softmax(sim, dim=-1) 
        
        if deterministic:
            _, indices = torch.topk(probs, k=top_k, dim=-1)
            indices = indices.squeeze(0)
            log_prob = None
        else:
            m = torch.distributions.Categorical(probs)
            indices = torch.multinomial(probs, num_samples=top_k, replacement=False).squeeze(0)
            log_prob = m.log_prob(indices).sum() 
            
        selected_advices = [self.V[i.item()] for i in indices]
        P_adv = " Guidance: " + " ".join(selected_advices)
        
        return P_adv, log_prob, probs

class DiagnosisModule(nn.Module):
    def __init__(self, in_channels=3, seq_len=60, d_q=128, n_opt=50, tau=0.1):
        super().__init__()
        self.encoder = DiagnosisEncoder(in_channels, seq_len, d_q)
        self.retrieval = AdviceRetrieval(d_q, n_opt, tau)
        
    def forward(self, backtest_metrics, top_k=2, deterministic=False):
        q = self.encoder(backtest_metrics)
        P_adv, log_prob, _ = self.retrieval(q, top_k, deterministic)
        return P_adv, log_prob


if __name__ == "__main__":
    mock_backtest_metrics = torch.randn(1, 3, 60)
    
    diagnosis_module = DiagnosisModule(in_channels=3, seq_len=60, d_q=128, n_opt=50, tau=0.1)
    
    p_adv_train, log_prob = diagnosis_module(mock_backtest_metrics, top_k=2, deterministic=False)
    print(f"【训练模式采样】\n生成的文本建议 (P_adv):\n{p_adv_train}")
    print(f"Log Prob (for RL): {log_prob.item():.4f}\n")
    
    p_adv_infer, _ = diagnosis_module(mock_backtest_metrics, top_k=2, deterministic=True)
    print(f"【推理模式选取】\n生成的文本建议 (P_adv):\n{p_adv_infer}")