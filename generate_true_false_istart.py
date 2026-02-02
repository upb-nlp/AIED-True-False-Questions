from generate_utils import TrueFalseGenerator
import json

dataset = json.load(open("True-False-Questions/true_false_statements_istart.json", "r"))
for METHOD in ['distractors_v2', 'boolq', 'minicheck']:
    for truth_value in ['true', 'false']:
        generator = TrueFalseGenerator(model_name=f"qwen3_4b_true_false_sft_{METHOD}_ONLY_{truth_value.upper()}")

        prompts = []
        for t in dataset:
            prompts.append(f"Generate a {truth_value} statement based on the following text:\n{t['text']}")
        statements = generator.generate_statements(prompts, num_samples=5)

        for data, stats in zip(dataset, statements):
            data[f"{truth_value}_statements_{METHOD}"] = stats
        
        del generator

json.dump(dataset, open("True-False-Questions/true_false_statements_istart_updated.json", "w"), indent=4)