from transformers import AutoModelForCausalLM, AutoTokenizer
import huggingface_hub
from dotenv import load_dotenv
import os

load_dotenv()
HF_TOKEN = os.environ.get("HF_TOKEN")
huggingface_hub.login(token=HF_TOKEN)


model_name = "Qwen/Qwen3-4B-Instruct-2507"
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_name)

messages = [
    {"role": "user", "content": "외과 간호는 수술 전후 환자의 간호를 전문으로 하는 분야로, 인체의 여러 시스템에 대한 심층 이해와 정밀한 간호 기술을 요구합니다. 외과 간호사는 수술 팀의 일원으로 활동하며, 수술 준비, 마취 관리, 수술 중 환자 모니터링, 그리고 회복실에서의 간호를 수행합니다. 이들은 감염 예방, 통증 관리, 그리고 환자의 전반적인 회복을 촉진하기 위해 필수적인 역할을 합니다. 따라서 외과 간호사는 체계적인 평가 및 간호 계획 수립에 대한 전문성을 갖추어야 하며, 환자의 안전과 회복을 최우선으로 고려하는 접근법이 필요합니다. 이 텍스트를 원래 의미를 유지하면서 초등학생 수준 어휘와 문법만 사용해 다시 써 주세요."},
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# conduct text completion
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=16384
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

content = tokenizer.decode(output_ids, skip_special_tokens=True)

print("content:", content)