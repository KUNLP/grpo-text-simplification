from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig
from transformers import BitsAndBytesConfig

# ==== 사용자 모듈/데이터셋/리워드 ====
from generation_callback import GenerationCallback
from rewards.reward_functions import KGF, BERTScore
from load_dataset import load_dataset

# ---------------------------
# 1) 리워드 함수 정의 
# ---------------------------
kgf = KGF(file_path="data/korean_vocab_grades_list.xlsx")
bertscore = BERTScore()
print('scorer and simplifier model loaded')

def kgf_reward(prompts=None, completions=None, completions_ids=None, trainer_state=None, **kwargs):
    scores = []
    # print(f"{kwargs['target_level']} 모델 예측: {completions}")
    for completion, target_level in zip(completions, kwargs["target_level"]):
        score = kgf.calculate_score(completion, target_level)
        scores.append(score)
    return scores

def bertscore_reward(prompts=None, completions=None, completions_ids=None, trainer_state=None, **kwargs):
    scores = []
    print(f"{kwargs['target_level']} 모델 예측: {completions}")
    for completion, source_text in zip(completions, kwargs["source_text"]):
        score = bertscore.calculate_score(references=[source_text], predictions=[completion])   
        scores.append(score)
    return scores

# ---------------------------
# 2) 데이터셋 로드
#    (train_dataset 아이템에 최소한 prompt / source_text가 있어야 함)
# ---------------------------

train_dataset = load_dataset()
train_dataset = train_dataset.shuffle(seed=42).select(range(500))

# ---------------------------
# 3) QLoRA: 4bit 양자화 설정
# ---------------------------
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",      # nf4 권장
    bnb_4bit_compute_dtype="float16",  # bfloat16에서 float16으로 변경
    bnb_4bit_use_double_quant=True  # 메모리 추가 절감
)

# ---------------------------
# 5) LoRA 어댑터 설정 (QLoRA)
# ---------------------------
peft_cfg = LoraConfig(
    r=16, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    task_type="CAUSAL_LM",
    inference_mode=False,  # 추론 모드 비활성화
    bias="none"  # 바이어스 파라미터 제외
)

# ---------------------------
# 6) GRPO 학습 설정 (8bit 옵티마이저 권장)
# ---------------------------
training_args = GRPOConfig(
    output_dir="./output/grpo_training",  # 로컬 output 디렉토리로 변경
    max_steps=2000,  # max_steps 설정 추가
    per_device_train_batch_size=1,  # 배치 크기 설정
    gradient_accumulation_steps=2,  # 그래디언트 누적 스텝
    learning_rate=1e-4,  # 학습률 설정
    max_grad_norm=1.0,                      # ✅ 그래드 클립
    save_steps=50,  # 저장 스텝
    logging_steps=10,  # 로깅 스텝
    warmup_steps=50,  # 워밍업 스텝
    remove_unused_columns=False,  # 사용하지 않는 컬럼 제거 비활성화
    generation_batch_size=8, 
    num_generations=8,  # num_generations 설정
    fp16=True,  # bf16에서 fp16으로 변경
    ddp_find_unused_parameters=False,  # DDP 호환성을 위한 설정
    ddp_bucket_cap_mb=25,  # DDP 버킷 크기 설정
    generation_kwargs={
        "max_new_tokens": 512,
    }
)

# ---------------------------
# 7) GRPOTrainer 구성 & 학습 시작
# ---------------------------
from transformers import TrainerCallback, AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen3-4B-Instruct-2507"
# peft_config는 기존 코드에 정의된 것을 사용한다고 가정합니다.
# bnb_cfg, kgf_reward, train_dataset도 정의되어 있다고 가정합니다.

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token # pad 토큰이 없으면 eos 토큰으로 설정

# 모델을 직접 로드해야 콜백에 전달할 수 있습니다.
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_cfg, # 기존 코드의 bnb_cfg
)
test_prompts = ["인간 피드백을 통한 강화 학습(Human-in-the-loop Reinforcement Learning)은 RL 에이전트가 환경에서 상호작용하는 과정에서 사람의 피드백을 활용하여 정책을 개선하는 방식입니다. 이 접근법은 보상 함수를 명시적으로 설계하는 데 어려움이 있을 때, 사용자의 주관적 평가를 통해 에이전트의 행동을 조정하여 학습 효율성을 극대화합니다. 이를 통해 복잡하고 동적인 환경에서도 더 나은 성능을 발휘할 수 있으며, 인간의 직관과 경험을 RL 프로세스에 통합할 수 있는 장점이 있습니다.이 텍스트를 원래 의미를 유지하면서 초등학생 수준 어휘와 문법만 사용해 다시 써 주세요. 출력은 한 단락으로 제공하며, 머리말·설명·인사말·제목·인용부호·불릿·코드블록을 넣지 마세요."]
generation_callback = GenerationCallback(tokenizer, model, test_prompts, generation_interval=10)

trainer = GRPOTrainer(
    model=model,
    reward_funcs=[kgf_reward],
    args=training_args,
    train_dataset=train_dataset,
    peft_config=peft_cfg,
    callbacks=[generation_callback]
)

trainer.train()