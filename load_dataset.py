from transformers import AutoTokenizer
from datasets import Dataset
import json


tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")

def load_dataset():
    with open('data/topics_with_expert_text.json', 'r') as f:
        data = json.load(f)

    dataset = []
    for items in data.values():
        for item in items['keywords']:
            ref = item['expert_text']
            topic = item['label']
            for target_level in ['초등학생', '중학생', '고등학생']:
                prompt = f"""
{ref} 이 텍스트를 원래 의미를 유지하면서 {target_level} 수준 어휘와 문법만 사용해 다시 써 주세요. 
출력은 한 단락으로 제공하며, 머리말·설명·인사말·제목·인용부호·불릿·코드블록을 넣지 마세요.
"""
                messages = [
                    {"role": "user", "content": prompt}
                ]
                chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                dataset.append({"prompt": chat_text, "source_text": ref, "target_level": target_level, "topic": topic})
                
    train_dataset = Dataset.from_list(dataset)
    return train_dataset