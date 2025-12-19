from transformers import TrainerCallback
import torch


class GenerationCallback(TrainerCallback):
    def __init__(self, tokenizer, model, prompts, generation_interval=100):
        self.tokenizer = tokenizer
        self.model = model
        self.prompts = prompts
        self.generation_interval = generation_interval

    def on_log(self, args, state, control, logs=None, **kwargs):
        # 지정된 스텝 간격마다 생성 결과를 출력합니다.
        if state.global_step > 0 and state.global_step % self.generation_interval == 0:
            self.model.eval()  # 평가 모드로 전환
            print(f"\n--- [Step {state.global_step}] 모델 생성 결과 확인 ---")
            for prompt in self.prompts:
                messages = [
                    {"role": "user", "content": prompt}
                ]
                prompt_string = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self.tokenizer(prompt_string, return_tensors="pt").to(self.model.device)

                # 모델 답변 생성
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=512, # 콜백에서 사용할 최대 토큰 수
                        do_sample=True,
                        top_p=0.9,
                        temperature=0.7,
                        pad_token_id=self.tokenizer.pad_token_id
                    )
                
                # 생성된 답변 디코딩 및 출력
                response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                print(f"✅ Prompt: {prompt}")
                print(f"🤖 Response: {response}\n")
            print("-------------------------------------------\n")
            self.model.train() # 다시 학습 모드로 전환