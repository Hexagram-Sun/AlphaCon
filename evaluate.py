import torch
import pandas as pd
import numpy as np
from tqdm import tqdm

from data.data_provider import AlphaConDataProvider
from utils.evaluator import PandasAlphaEvaluator
from models.task_module import MarketContextEncoder
from models.diagnosis_module import DiagnosisModule
from models.action_module import ActionModule

def evaluate():
    print("=== 初始化 AlphaCon 测试流程 (In-Context Adaptation) ===")
    
    data_provider = AlphaConDataProvider()
    evaluator = PandasAlphaEvaluator()
    
    task_module = MarketContextEncoder(num_features=6, hidden_dim=128)
    diagnosis_module = DiagnosisModule(in_channels=3, seq_len=60, d_q=128, n_opt=50)
    action_module = ActionModule(model_name="HuggingFaceM4/tiny-random-LlamaForCausalLM", context_dim=128)
    
    try:
        task_module.load_state_dict(torch.load("saved_models/task_module.pth"))
        diagnosis_module.load_state_dict(torch.load("saved_models/diagnosis_module.pth"))
        print("模型权重加载成功。")
    except FileNotFoundError:
        print("警告：未找到预训练权重，使用随机初始化权重进行测试。")
        
    task_module.eval()
    diagnosis_module.eval()
    action_module.eval()
    
    test_dates = pd.date_range(start="2024-01-01", end="2025-04-01", freq='MS') 
    
    all_ic = []
    k_alphas = 3
    
    with torch.no_grad():
        for target_date in tqdm(test_dates, desc="In-Context Testing"):
            date_str = target_date.strftime("%Y-%m-%d")
            
            C_t, labels_t, D_future, D_labels = data_provider.get_real_data_slices(date_str, H=20, phase="test")
            if C_t is None:
                continue
                
            print(f"\n--- [Testing Date: {date_str}] ---")
            
            tensor_C = data_provider.df_to_tensor(C_t)
            c_vector, _ = task_module(tensor_C)
            
            generated_formulas = []
            portfolio_scores = None
            
            for j in range(k_alphas):
                draft_text = action_module.propose(c_vector, generated_formulas)
                draft_expr = _extract_expression_from_llm(draft_text)
                
                draft_scores = evaluator.execute_expression(draft_expr, C_t)
                backtest_array = evaluator.calculate_backtest_metrics(draft_scores, labels_t)
                backtest_tensor = torch.tensor(backtest_array, dtype=torch.float32).unsqueeze(0)
                advice_text, _, _ = diagnosis_module(backtest_tensor, deterministic=True)
                
                refined_text = action_module.refine(c_vector, draft_text, advice_text)
                refined_expr = _extract_expression_from_llm(refined_text)
                
                print(f"  [Alpha {j+1}] Adopted Formula: {refined_expr[:50]}...")
                generated_formulas.append(refined_expr)
                
                future_scores = evaluator.execute_expression(refined_expr, D_future)
                if future_scores is not None and not future_scores.empty:
                    if portfolio_scores is None:
                        portfolio_scores = future_scores
                    else:
                        portfolio_scores = (portfolio_scores + future_scores) / 2.0
                        
            if portfolio_scores is not None:
                df_final = pd.concat([portfolio_scores.rename('score'), D_labels], axis=1).dropna()
                test_ic = df_final.groupby(level='datetime').apply(lambda x: x['score'].corr(x['label'])).mean()
                all_ic.append(test_ic)
                print(f"  >>> Out-of-Sample Portfolio IC: {test_ic:.4f}")

    if all_ic:
        print("\n=== 最终测试报告 ===")
        print(f"平均 Portfolio IC: {np.mean(all_ic):.4f}")
        print(f"ICIR: {np.mean(all_ic) / np.std(all_ic):.4f}")

def _extract_expression_from_llm(text):
    import re, json
    try:
        matches = re.findall(r'\{.*?\}', text, re.DOTALL)
        if matches:
            data = json.loads(matches[0].replace('\n', ''))
            return data.get('expression', '0')
    except:
        pass
    return '0'

if __name__ == "__main__":
    evaluate()