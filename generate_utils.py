import os
from dotenv import load_dotenv
load_dotenv("env_variables.txt")
import torch
from tqdm import tqdm 
import random
random.seed(42)
from vllm import LLM, SamplingParams


class TrueFalseGenerator:
    def __init__(self, model_name):
        self.model_name = model_name
        self.llm = LLM(model=model_name, dtype=torch.bfloat16, max_model_len=2048*2, enable_prefix_caching=True)
        
    
    def generate_statements(self, prompts, num_samples, batch_size=64):
        sampling_params = SamplingParams(
            max_tokens=256,
            temperature=1,
            top_p=0.9,
            min_p=0.2,
            n=num_samples,
        )
        messages_list = [[{'role': 'user', 'content': prompt}] for prompt in prompts]

        responses = []
        for i in tqdm(range(0, len(messages_list), batch_size)):
            end_interval = min(i+batch_size, len(messages_list))

            texts = messages_list[i:end_interval]

            completion = self.llm.chat(texts, sampling_params, use_tqdm=False)

            res = []
            for comp in completion:
                outs = comp.outputs
                list_res = []
                list_res = [out.text for out in outs]
                res.append(list_res)
            responses += res
        return responses
    