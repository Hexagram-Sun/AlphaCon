import torch
import json
import re
from utils.prompts import get_proposer_prompt, get_refiner_prompt
import pandas as pd

class AlphaConEnv:
    def __init__(self, data_provider, evaluator, task_module, diagnosis_module, action_module, H=5, k_alphas=3):
        self.data_provider = data_provider
        self.evaluator = evaluator
        self.task_module = task_module
        self.diagnosis_module = diagnosis_module
        self.action_module = action_module
        self.H = H
        self.k_alphas = k_alphas
        
        self.current_C_t = None
        self.current_labels_t = None
        self.current_D_future = None
        self.current_D_labels = None

    def reset(self, target_date, phase="train"):
        C_t, labels_t, D_future, D_labels = self.data_provider.get_real_data_slices(target_date, self.H, phase)
        if C_t is None or C_t.empty:
            return False
            
        self.current_C_t = C_t
        self.current_labels_t = labels_t
        self.current_D_future = D_future
        self.current_D_labels = D_labels
        return True

    def _extract_expression_from_llm(self, text):
        try:
            matches = re.findall(r'\{.*?\}', text, re.DOTALL)
            if matches:
                data = json.loads(matches[0].replace('\n', ''))
                return data.get('expression', '0')
        except:
            pass
        return '0' 

    def step(self):
        trajectory = []
        portfolio_scores = None
        
        tensor_C = self.data_provider.df_to_tensor(self.current_C_t)
        c_vector, h_cls = self.task_module(tensor_C)
        
        generated_formulas = []
        
        for j in range(self.k_alphas):
            proposer_prompt = get_proposer_prompt(generated_formulas)
            draft_text = self.action_module._generate_with_soft_prompts(c_vector, proposer_prompt, adapter_name="proposer")
            draft_expr = self._extract_expression_from_llm(draft_text)
            
            draft_scores = self.evaluator.execute_expression(draft_expr, self.current_C_t)
            backtest_array = self.evaluator.calculate_backtest_metrics(draft_scores, self.current_labels_t)
            backtest_tensor = torch.tensor(backtest_array, dtype=torch.float32).unsqueeze(0)
            advice_text, log_prob, _ = self.diagnosis_module(backtest_tensor, deterministic=False)
            
            refiner_prompt = get_refiner_prompt(draft_expr, advice_text)
            refined_text = self.action_module._generate_with_soft_prompts(c_vector, refiner_prompt, adapter_name="refiner")
            refined_expr = self._extract_expression_from_llm(refined_text)
            
            future_scores = self.evaluator.execute_expression(refined_expr, self.current_D_future)
            r_act = self.evaluator.calc_marginal_contribution(portfolio_scores, future_scores, self.current_D_labels)
            
            future_scores = self.evaluator.execute_expression(refined_expr, self.current_D_future)
            
            r_act = self.evaluator.calc_marginal_contribution(portfolio_scores, future_scores, self.current_D_labels)
            
            if future_scores is not None and not future_scores.empty:
                generated_formulas.append(refined_expr)
                if portfolio_scores is None:
                    portfolio_scores = future_scores
                else:
                    portfolio_scores = (portfolio_scores + future_scores) / 2.0
            else:
                r_act = -0.1 
                
            trajectory.append({
                'c_vector': c_vector.detach(),       
                'proposer_prompt': proposer_prompt,  
                'draft_text': draft_text,            
                'draft_expr': draft_expr,            
                'refiner_prompt': refiner_prompt,    
                'refined_text': refined_text,        
                'refined_expr': refined_expr,        
                'advice_text': advice_text,
                'log_prob': log_prob,                
                'r_act': r_act                       
            })
            print(f"  [{j+1}/{self.k_alphas}] Expr: {refined_expr[:40]}... | Marginal IC: {r_act:.4f}")

        if portfolio_scores is not None:
            df_final = pd.concat([portfolio_scores.rename('score'), self.current_D_labels], axis=1).dropna()
            r_traj = df_final.groupby(level='datetime').apply(lambda x: x['score'].corr(x['label'])).mean()
        else:
            r_traj = -0.1
            
        print(f"  >>> Holistic Portfolio IC (R_traj): {r_traj:.4f}")

        return trajectory, r_traj, h_cls