import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, inject_adapter_in_model
from utils.prompts import get_proposer_prompt, get_refiner_prompt

class SoftPromptProjector(nn.Module):
    def __init__(self, context_dim=128, llm_hidden_dim=4096, num_soft_tokens=5):
        super().__init__()
        self.num_soft_tokens = num_soft_tokens
        self.llm_hidden_dim = llm_hidden_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(context_dim, 512),
            nn.ReLU(),
            nn.Linear(512, num_soft_tokens * llm_hidden_dim)
        )

    def forward(self, c):
        B = c.size(0)
        soft_prompts = self.mlp(c)
        soft_prompts = soft_prompts.view(B, self.num_soft_tokens, self.llm_hidden_dim)
        return soft_prompts


class ActionModule(nn.Module):
    def __init__(self, model_name="meta-llama/Meta-Llama-3-8B-Instruct", context_dim=128):
        super().__init__()
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Loading LLM backbone (this may take a while)...")
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        for param in self.llm.parameters():
            param.requires_grad = False

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        self.llm.add_adapter(lora_config, adapter_name="proposer")
        self.llm.add_adapter(lora_config, adapter_name="refiner")
        
        hidden_size = self.llm.config.hidden_size
        self.soft_projector = SoftPromptProjector(context_dim=context_dim, llm_hidden_dim=hidden_size)
        self.soft_projector.to(self.llm.device).to(self.llm.dtype)

    def _generate_with_soft_prompts(self, c, text_prompt, adapter_name, max_new_tokens=100):
        self.llm.set_adapter(adapter_name)
        device = self.llm.device
        
        c = c.to(device).to(self.llm.dtype) 
        soft_prompts = self.soft_projector(c) 
        
        inputs = self.tokenizer(text_prompt, return_tensors="pt").to(device)
        input_ids = inputs.input_ids
        word_embeddings = self.llm.get_input_embeddings()(input_ids) 
        
        inputs_embeds = torch.cat([soft_prompts, word_embeddings], dim=1)
        
        outputs = self.llm.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text.strip()

    def propose(self, c, current_alpha_set):
        prompt = get_proposer_prompt(current_alpha_set)
        
        draft_alpha_json_str = self._generate_with_soft_prompts(c, prompt, adapter_name="proposer")
        return draft_alpha_json_str

    def refine(self, c, draft_alpha_expr, advice_text):
        prompt = get_refiner_prompt(draft_alpha_expr, advice_text)
        
        refined_alpha_json_str = self._generate_with_soft_prompts(c, prompt, adapter_name="refiner")
        return refined_alpha_json_str


if __name__ == "__main__":
    TEST_MODEL = "HuggingFaceM4/tiny-random-LlamaForCausalLM" 
    
    print("Initializing Action Module...")
    action_module = ActionModule(model_name=TEST_MODEL, context_dim=128)
    
    mock_c = torch.randn(1, 128)
    
    print("\n--- 1. Proposing Draft Alpha ---")
    draft_alpha = action_module.propose(mock_c, current_alpha_set=["Mean(Close, 5) / Close"])
    print(f"Generated Draft Alpha (f_p): {draft_alpha}")
    
    mock_advice = "Smooth the signal using a time-series moving average."
    
    print("\n--- 2. Refining Alpha ---")
    refined_alpha = action_module.refine(mock_c, draft_alpha, mock_advice)
    print(f"Generated Refined Alpha (f_r): {refined_alpha}")