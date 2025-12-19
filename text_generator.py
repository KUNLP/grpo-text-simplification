from transformers import AutoModelForCausalLM, AutoTokenizer
import huggingface_hub
from dotenv import load_dotenv
import os
from typing import List, Dict


class TextGenerator:
    """
    Hugging Face 모델을 사용하여 텍스트 생성을 담당하는 클래스
    """
    
    def __init__(self, model_name: str = "Qwen/Qwen3-4B-Instruct-2507"):
        """
        TextGenerator 초기화
        
        Args:
            model_name (str): 사용할 모델 이름
            hf_token (str, optional): Hugging Face 토큰. None이면 환경변수에서 가져옴
        """
        
        # 환경변수에서 토큰 로드
        load_dotenv()
        hf_token = os.environ.get("HF_TOKEN")
        
        huggingface_hub.login(token=hf_token)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        

    def generate_text(self, 
                     messages: List[Dict[str, str]], 
                     max_new_tokens: int = 256,
                     **kwargs) -> str:
        """
        주어진 메시지에 대해 텍스트를 생성합니다.
        
        Args:
            messages (List[Dict[str, str]]): 대화 메시지 리스트
            max_new_tokens (int): 생성할 최대 토큰 수
            **kwargs: generate 메서드에 전달할 추가 인자들
            
        Returns:
            str: 생성된 텍스트
        """
        
        # 채팅 템플릿 적용
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        # 모델 입력 준비
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        # 텍스트 생성
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            **kwargs
        )
        
        # 생성된 부분만 추출
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        
        return content
    

if __name__ == "__main__":
    generator = TextGenerator()
    
    # 예시 텍스트
    original_text = """외과 간호는 수술 전후 환자의 간호를 전문으로 하는 분야로, 인체의 여러 시스템에 대한 심층 이해와 정밀한 간호 기술을 요구합니다. 외과 간호사는 수술 팀의 일원으로 활동하며, 수술 준비, 마취 관리, 수술 중 환자 모니터링, 그리고 회복실에서의 간호를 수행합니다. 이들은 감염 예방, 통증 관리, 그리고 환자의 전반적인 회복을 촉진하기 위해 필수적인 역할을 합니다. 따라서 외과 간호사는 체계적인 평가 및 간호 계획 수립에 대한 전문성을 갖추어야 하며, 환자의 안전과 회복을 최우선으로 고려하는 접근법이 필요합니다."""
    target_level = "중학생"
    
    prompt = f"{original_text} 이 텍스트를 원래 의미를 유지하면서 {target_level} 수준 어휘와 문법만 사용해 다시 써 주세요."
    messages = [{"role": "user", "content": prompt}]
    
    simplified_text = generator.generate_text(messages)
    
    print("원본 텍스트:")
    print(original_text)
    print("\n단순화된 텍스트:")
    print(simplified_text)
