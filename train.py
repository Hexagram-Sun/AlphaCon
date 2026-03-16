import torch
import pandas as pd
from tqdm import tqdm

from data.data_provider import AlphaConDataProvider
from utils.evaluator import PandasAlphaEvaluator
from models.task_module import MarketContextEncoder
from models.diagnosis_module import DiagnosisModule
from models.action_module import ActionModule
from rl.environment import AlphaConEnv
from rl.ppo_trainer import AlphaConPPOTrainer

def train():
    print("=== 初始化 AlphaCon 训练流程 ===")
    
    data_provider = AlphaConDataProvider()
    evaluator = PandasAlphaEvaluator()
    
    TEST_MODEL = "HuggingFaceM4/tiny-random-LlamaForCausalLM" 
    
    task_module = MarketContextEncoder(num_features=6, hidden_dim=128)
    diagnosis_module = DiagnosisModule(in_channels=3, seq_len=60, d_q=128, n_opt=50)
    action_module = ActionModule(model_name=TEST_MODEL, context_dim=128)
    
    env = AlphaConEnv(data_provider, evaluator, task_module, diagnosis_module, action_module, H=5, k_alphas=3)
    trainer = AlphaConPPOTrainer(task_module, diagnosis_module, action_module)
    
    train_dates = pd.date_range(start="2012-04-01", end="2022-12-31", freq='W-MON') 
    
    history_h_cls = []
    MAX_HISTORY = 10 
    
    print(f"开始训练，共计 {len(train_dates)} 个滚动窗口...")
    
    for epoch in range(1): 
        for i, target_date in enumerate(tqdm(train_dates, desc="Rolling Training")):
            date_str = target_date.strftime("%Y-%m-%d")
            
            success = env.reset(date_str, phase="train")
            if not success:
                continue 
                
            print(f"\n--- [Time Step t: {date_str}] ---")
            
            trajectory, r_traj, h_cls_current = env.step()
            
            if r_traj == -0.1 and not trajectory:
                print("  生成失败，跳过本次更新。")
                continue
                
            h_cls_negatives = None
            if len(history_h_cls) > 0:
                h_cls_negatives = torch.cat(history_h_cls, dim=0).mean(dim=1) 
                
            action_loss, task_loss = trainer.update(
                trajectory=trajectory, 
                r_traj=r_traj, 
                h_cls_current=h_cls_current, 
                h_cls_negatives=h_cls_negatives
            )
            
            history_h_cls.append(h_cls_current.detach())
            if len(history_h_cls) > MAX_HISTORY:
                history_h_cls.pop(0)
                
    print("=== 保存模型权重 ===")
    torch.save(task_module.state_dict(), "saved_models/task_module.pth")
    torch.save(diagnosis_module.state_dict(), "saved_models/diagnosis_module.pth")
    action_module.llm.save_pretrained("saved_models/action_module_lora")
    print("训练完成！")

if __name__ == "__main__":
    train()