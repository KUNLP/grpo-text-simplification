import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
import os
from typing import Optional, Union, Dict, Any
import json


# checkpoint_path = "output/KGF_only/checkpoint-100"
# tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
# model = AutoModelForCausalLM.from_pretrained(checkpoint_path)

# prompt="인간 피드백을 통한 강화 학습(Human-in-the-loop Reinforcement Learning)은 RL 에이전트가 환경에서 상호작용하는 과정에서 사람의 피드백을 활용하여 정책을 개선하는 방식입니다. 이 접근법은 보상 함수를 명시적으로 설계하는 데 어려움이 있을 때, 사용자의 주관적 평가를 통해 에이전트의 행동을 조정하여 학습 효율성을 극대화합니다. 이를 통해 복잡하고 동적인 환경에서도 더 나은 성능을 발휘할 수 있으며, 인간의 직관과 경험을 RL 프로세스에 통합할 수 있는 장점이 있습니다. 이 텍스트를 원래 의미를 유지하면서 초등학생 수준 어휘와 문법만 사용해 다시 써 주세요. 출력은 한 단락으로 제공하며, 머리말·설명·인사말·제목·인용부호·불릿·코드블록을 넣지 마세요."

# inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.to(device)
# inputs = {k: v.to(device) for k, v in inputs.items()}
# with torch.no_grad():
#     outputs = model.generate(
#         **inputs,
#         max_length=512,
#         do_sample=True,
#         pad_token_id=tokenizer.eos_token_id,
#         eos_token_id=tokenizer.eos_token_id,
#     )

# # 생성된 토큰을 텍스트로 디코딩
# generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

# # 프롬프트 부분 제거하고 생성된 부분만 반환
# if generated_text.startswith(prompt):
#     generated_text = generated_text[len(prompt):].strip()

# print("생성된 텍스트:")
# print(generated_text)
# print("\n" + "="*50 + "\n")

# pip install kss transformers torch
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import kss
from typing import List, Tuple

MODEL = "joeddav/xlm-roberta-large-xnli"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
mdl = AutoModelForSequenceClassification.from_pretrained(MODEL).to(DEVICE).eval()

# ---- 동적 라벨 매핑 (중요) ----
# id2label 예: {0:'contradiction',1:'neutral',2:'entailment'} 혹은 대소문자/스페이스 차이
id2label = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()} \
           if hasattr(mdl.config, "id2label") and mdl.config.id2label else {
               0:"contradiction", 1:"neutral", 2:"entailment"
           }
label2id = {v:k for k,v in id2label.items()}
IDX_C = label2id.get("contradiction", 0)
IDX_N = label2id.get("neutral", 1)
IDX_E = label2id.get("entailment", 2)

def split_ko(text: str) -> List[str]:
    return [s.strip() for s in kss.split_sentences(text) if s.strip()]

@torch.no_grad()
def nli_probs_batch(premises: List[str], hypotheses: List[str], max_length=256, batch_size=16,
                    both_directions=False) -> List[Tuple[float,float,float]]:
    """각 (premise, hypothesis) 쌍에 대해 (c, n, e) 확률을 반환.
       both_directions=True면 (p,h)와 (h,p)를 둘 다 돌려 entail/contra를 각각 max로 결합."""
    assert len(premises) == len(hypotheses)
    def run_batch(ps, hs):
        enc = tok(ps, hs, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        enc = {k:v.to(DEVICE) for k,v in enc.items()}
        logits = mdl(**enc).logits
        probs = F.softmax(logits, dim=-1).cpu()
        return probs

    out = []
    for i in range(0, len(premises), batch_size):
        ps = premises[i:i+batch_size]
        hs = hypotheses[i:i+batch_size]
        probs = run_batch(ps, hs)
        if both_directions:
            probs_rev = run_batch(hs, ps)
            # 방향별 확률을 보수적으로 결합
            c = torch.max(probs[:, IDX_C], probs_rev[:, IDX_C])
            n = torch.max(probs[:, IDX_N], probs_rev[:, IDX_N])
            e = torch.max(probs[:, IDX_E], probs_rev[:, IDX_E])
            merged = torch.stack([c,n,e], dim=1)
            out.append(merged)
        else:
            out.append(probs)
    probs_all = torch.cat(out, dim=0).tolist()
    return [(p[IDX_C], p[IDX_N], p[IDX_E]) for p in probs_all]

def summac_style_score_ko(document: str, summary: str,
                          contra_penalty=0.08, max_length=256, topk=3, both_directions=True):
    doc_sents = split_ko(document)
    sum_sents = split_ko(summary)
    if not doc_sents or not sum_sents:
        return 0.0

    # 간단한 후보 축소: 요약 문장마다 길이 가까운 문장 위주로 top-k만 비교 (속도/잡음 완화용)
    def candidates_for(h):
        hs_len = len(h)
        scored = sorted(doc_sents, key=lambda p: abs(len(p) - hs_len))
        return scored[:max(topk, 1)]

    entail_scores, contra_scores = [], []
    for h in sum_sents:
        cands = candidates_for(h)
        ps = []
        hs = []
        for p in cands:
            ps.append(p)
            hs.append(h)
        if not ps:
            entail_scores.append(0.0); contra_scores.append(0.0); continue
        probs = nli_probs_batch(ps, hs, max_length=max_length, both_directions=both_directions)
        # 후보 중 가장 좋은 entail / 가장 나쁜 contradiction
        e_max = max(pr[2] for pr in probs)
        c_max = max(pr[0] for pr in probs)
        entail_scores.append(float(e_max))
        contra_scores.append(float(c_max))

    entail_mean = sum(entail_scores)/len(entail_scores)
    contra_mean = sum(contra_scores)/len(contra_scores)
    score = max(0.0, min(1.0, entail_mean - contra_penalty*contra_mean))
    return {
        "score": score,
        "entail_mean": entail_mean,
        "contra_mean": contra_mean,
        "per_sent_entail": entail_scores,
        "per_sent_contra": contra_scores,
    }

# ---- 사용 예시 ----
doc = "인간 피드백을 통한 강화 학습(Human-in-the-loop Reinforcement Learning)은 RL 에이전트가 환경에서 상호작용하는 과정에서 사람의 피드백을 활용하여 정책을 개선하는 방식입니다. 이 접근법은 보상 함수를 명시적으로 설계하는 데 어려움이 있을 때, 사용자의 주관적 평가를 통해 에이전트의 행동을 조정하여 학습 효율성을 극대화합니다. 이를 통해 복잡하고 동적인 환경에서도 더 나은 성능을 발휘할 수 있으며, 인간의 직관과 경험을 RL 프로세스에 통합할 수 있는 장점이 있습니다."
summ_ok = "인간 피드백을 통한 강화 학습은 AI가 사람처럼 배우는 방법 중 하나예요. AI가 스스로 배우는 대신, 사람이 AI에게 어떻게 행동하면 좋을지 알려주는 거예요. 예를 들어, 사람이 로봇에게 \"이 부분에서 조금 더 빠르게 해\"라고 말해주면, AI는 그 말을 듣고 로봇의 행동을 조정해요. 이렇게 하면 로봇이 더 잘할 수 있고, 복잡하지 않은 상황에서도 더 똑똑하게 작동하게 돼요. 이 방법은 사람의 경험과 지식을 AI에 녹여내는 멋진 방법이에요."
summ_bad = "국회는 오늘 예산안을 부결했고 지출은 2% 줄었다."

print(summac_style_score_ko(doc, summ_ok))
print(summac_style_score_ko(doc, summ_bad))