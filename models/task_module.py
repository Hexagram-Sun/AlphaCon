import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        attn_weights = self.attention(x) 
        attn_weights = F.softmax(attn_weights, dim=-2) 
        
        c = torch.matmul(attn_weights.transpose(-1, -2), x) 
        return c.squeeze(-2) 


class MarketContextEncoder(nn.Module):
    def __init__(self, num_features=6, hidden_dim=128, num_layers=2, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.feature_proj = nn.Linear(num_features, hidden_dim)
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.attn_pool = AttentionPooling(hidden_dim)

    def forward(self, x):
        B, N, L, F_dim = x.shape
        
        x = x.view(B * N, L, F_dim)
        x = self.feature_proj(x) 
        
        cls_tokens = self.cls_token.expand(B * N, -1, -1) 
        x = torch.cat((cls_tokens, x), dim=1) 
        
        out = self.transformer(x) 
        
        h_cls = out[:, 0, :] 
        h_cls = h_cls.view(B, N, self.hidden_dim) 
        
        c = self.attn_pool(h_cls) 
        
        return c, h_cls 

    def compute_infonce_loss(self, h_cls_current, h_cls_negatives, tau=0.1):
        B, N, hidden_dim = h_cls_current.shape
        assert B == 1, "InfoNCE loss implementation assumes batch size of 1 for simplicity"
        
        indices = torch.randperm(N)
        split_idx = N // 2
        idx_A, idx_B = indices[:split_idx], indices[split_idx:]
        
        h_A = h_cls_current[:, idx_A, :] 
        h_B = h_cls_current[:, idx_B, :] 
        
        c_A = self.attn_pool(h_A).squeeze(0) 
        c_B = self.attn_pool(h_B).squeeze(0) 
        
        sim_pos = F.cosine_similarity(c_A.unsqueeze(0), c_B.unsqueeze(0)) / tau
        
        sim_neg = F.cosine_similarity(c_A.unsqueeze(0), h_cls_negatives) / tau
        
        numerator = torch.exp(sim_pos)
        denominator = numerator + torch.sum(torch.exp(sim_neg))
        loss = -torch.log(numerator / denominator)
        
        return loss

if __name__ == "__main__":
    B, N, L, F_dim = 1, 300, 60, 6 
    mock_market_data = torch.randn(B, N, L, F_dim)
    
    encoder = MarketContextEncoder(num_features=F_dim, hidden_dim=128, num_layers=2, num_heads=4)
    
    context_vector, h_cls = encoder(mock_market_data)
    
    mock_negatives = torch.randn(10, 128) 
    nce_loss = encoder.compute_infonce_loss(h_cls, mock_negatives)
    print(f"InfoNCE Loss: {nce_loss.item():.4f}")