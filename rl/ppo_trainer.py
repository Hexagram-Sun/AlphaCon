import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

class AlphaConPPOTrainer:
    def __init__(self, task_module, diagnosis_module, action_module,
                 lr_task=1e-6, lr_action=1e-7, 
                 clip_ratio=0.2, kl_beta=0.01, contrastive_weight=0.1):
        
        self.task_module = task_module
        self.diagnosis_module = diagnosis_module
        self.action_module = action_module
        
        self.clip_ratio = clip_ratio
        self.kl_beta = kl_beta
        self.contrastive_weight = contrastive_weight
        
        task_params = (
            list(self.task_module.parameters()) + 
            list(self.diagnosis_module.parameters())
        )
        self.task_optimizer = AdamW(task_params, lr=lr_task)
        
        action_params = [p for p in self.action_module.parameters() if p.requires_grad]
        self.action_optimizer = AdamW(action_params, lr=lr_action)
        
        self.value_baseline_traj = 0.0
        self.value_baseline_act = 0.0

    def compute_llm_log_prob(self, prompt, generated_text, adapter_name):
        return torch.tensor(-1.0, requires_grad=True)
        
    def get_kl_penalty(self, prompt, generated_text, adapter_name):
        return torch.tensor(0.05, requires_grad=True)
    
    def get_log_prob_and_kl(self, c_vector, text_prompt, generated_text, adapter_name):
        llm = self.action_module.llm
        tokenizer = self.action_module.tokenizer
        device = llm.device
        
        prompt_tokens = tokenizer(text_prompt, return_tensors="pt").input_ids.to(device)
        gen_tokens = tokenizer(generated_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        full_tokens = torch.cat([prompt_tokens, gen_tokens], dim=1)
        
        soft_prompts = self.action_module.soft_projector(c_vector) 
        word_embeds = llm.get_input_embeddings()(full_tokens)
        inputs_embeds = torch.cat([soft_prompts, word_embeds], dim=1)
        
        S = soft_prompts.shape[1]
        P = prompt_tokens.shape[1]
        G = gen_tokens.shape[1]
        
        llm.set_adapter(adapter_name)
        outputs = llm(inputs_embeds=inputs_embeds)
        logits = outputs.logits 
        
        shift_logits = logits[0, S + P - 1 : -1, :] 
        shift_labels = gen_tokens[0, :]             
        
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
        total_log_prob = token_log_probs.sum()
        
        with llm.disable_adapter():
            with torch.no_grad():
                base_outputs = llm(inputs_embeds=inputs_embeds)
                base_logits = base_outputs.logits[0, S + P - 1 : -1, :]
        
        policy_probs = F.softmax(shift_logits.detach(), dim=-1)
        base_log_probs = F.log_softmax(base_logits, dim=-1)
        
        kl_div = F.kl_div(base_log_probs, policy_probs, reduction='batchmean', log_target=False)
        
        return total_log_prob, kl_div

    def update(self, trajectory, r_traj, h_cls_current, h_cls_negatives=None):
        self.value_baseline_traj = 0.9 * self.value_baseline_traj + 0.1 * r_traj
        a_traj = r_traj - self.value_baseline_traj
        a_traj_tensor = torch.tensor(a_traj, dtype=torch.float32)

        action_losses = []
        retrieval_log_probs = []
        
        for step_data in trajectory:
            r_act = step_data['r_act']
            self.value_baseline_act = 0.9 * self.value_baseline_act + 0.1 * r_act
            a_act = r_act - self.value_baseline_act
            
            retrieval_log_probs.append(step_data['log_prob'])
            
            log_p_draft, kl_draft = self.get_log_prob_and_kl(
                step_data['c_vector'], 
                step_data['proposer_prompt'], 
                step_data['draft_expr'], 
                "proposer"
            )
            
            log_p_refined, kl_refined = self.get_log_prob_and_kl(
                step_data['c_vector'], 
                step_data['refiner_prompt'], 
                step_data['refined_expr'], 
                "refiner"
            )
            
            loss_proposer = -log_p_draft * a_act + self.kl_beta * kl_draft
            loss_refiner = -log_p_refined * a_act + self.kl_beta * kl_refined
            
            action_losses.append(loss_proposer + loss_refiner)

        self.action_optimizer.zero_grad()
        total_action_loss = torch.stack(action_losses).mean()
        total_action_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.action_module.parameters(), max_norm=1.0)
        self.action_optimizer.step()

        self.task_optimizer.zero_grad()
        
        stacked_log_probs = torch.stack(retrieval_log_probs)
        ratio = torch.exp(stacked_log_probs - stacked_log_probs.detach()) 
        
        surr1 = ratio * a_traj_tensor
        surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * a_traj_tensor
        loss_ppo_task = -torch.min(surr1, surr2).mean() 
        
        if h_cls_negatives is not None:
            loss_nce = self.task_module.compute_infonce_loss(h_cls_current, h_cls_negatives)
        else:
            loss_nce = torch.tensor(0.0)
            
        total_task_loss = loss_ppo_task + self.contrastive_weight * loss_nce
        
        total_task_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.task_module.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.diagnosis_module.parameters(), max_norm=1.0)
        self.task_optimizer.step()
        
        print(f"  [Update] Action Loss: {total_action_loss.item():.4f} | Task Loss (PPO+NCE): {total_task_loss.item():.4f}")
        return total_action_loss.item(), total_task_loss.item()