import json
import pandas as pd
import re
import os
from tqdm import tqdm
import MeCab
import evaluate
import math


class KGF:
    def __init__(self, file_path):
        self.df = pd.read_excel(file_path, sheet_name=5)
    
    def _mecab_pos(self, text: str):
        TAGGER = MeCab.Tagger()
        node = TAGGER.parseToNode(text)
        morphs = []
        while node:
            if node.surface:
                features = node.feature.split(",")
                pos = features[0]  # 품사 태그
                morphs.append((node.surface, pos))
            node = node.next
        return morphs
    
    def _extract_noun_vocabulary_grades(self, text, topic):
        # --- 형태소 분석 (MeCab) ---
        morphs = self._mecab_pos(text)
        # --- 명사만 추출 (MeCab 품사: NNG/NNP/NNB/NR/NP 등) ---
        noun_tags = {'NNG', 'NNP'}
        words = [w for (w, p) in morphs if p in noun_tags]
        unique_words = list(set(words))
        
        # --- topic에서 명사 추출하여 제외할 단어 목록 생성 ---
        topic_morphs = self._mecab_pos(topic)
        topic_nouns = [w for (w, p) in topic_morphs if p in noun_tags]
        exclude_words = set(topic_nouns)
        
        # --- topic에 포함된 단어 제외하고 데이터프레임에서 어휘 찾기 (정확 일치) ---
        found_vocabs = {}
        for word in unique_words:
            if word in found_vocabs or word in exclude_words:
                continue
            matches = self.df[self.df['어휘'] == word]
            found_vocabs[word] = int(matches.iloc[0]['등급'][0]) if not matches.empty else 6

        return found_vocabs


    def calculate_score(self, text, target_level=None, topic=None):
        found_vocabs = self._extract_noun_vocabulary_grades(text, topic)
        
        # 문장 수, 단어 수, 어려운 단어 수
        sentence_count = len(re.split(r'(?<=[.!?])\s+', text.strip()))
        word_count = len(found_vocabs)
        difficult_word_count = len([grade for grade in found_vocabs.values() if grade >= 2])
        
        # 거닝포그 점수 계산
        # Gunning Fog Index = 0.4 × ((단어 수 / 문장 수) + 100 × (어려운 단어 수 / 단어 수))
        if sentence_count > 0 and word_count > 0:
            avg_words_per_sentence = word_count / sentence_count
            difficult_word_ratio = difficult_word_count / word_count
            gunning_fog_score = 0.4 * (avg_words_per_sentence + 100 * difficult_word_ratio)
        else:
            gunning_fog_score = 0
            print(f"문장 수 또는 단어 수가 0입니다. Gunning Fog 점수: {gunning_fog_score}, {text}")
        
        # target_level이 주어진 경우 거리에 따라 보상 조정
        if target_level:
            # target_level에 따른 목표 거닝포그 점수 설정
            target_scores = {
                '초등학생': 5.0,  # 초등학생 수준
                '중학생': 11.0,   # 중학생 수준  
                '고등학생': 15.0  # 고등학생 수준
            }
            
            target_score = target_scores.get(target_level, 10.0)
            
            # z-정규화를 사용한 보상 계산
            # 거닝포그 점수의 일반적인 분포 범위를 고려한 표준편차 설정
            std_dev = 2.0  # 거닝포그 점수의 일반적인 표준편차
            
            # z-score 계산
            z_score = (gunning_fog_score - target_score) / std_dev
            
            # z-score를 보상으로 변환 (표준정규분포의 확률밀도함수 사용)
            reward = math.exp(-0.5 * z_score * z_score) / math.sqrt(2 * math.pi)
            
            return reward
        
        return gunning_fog_score

class BERTScore:
    def __init__(self):
        self.scorer = evaluate.load('bertscore')

    def calculate_score(self, references, predictions):
        scores = self.scorer.compute(predictions=predictions, references=references, model_type='bert-base-multilingual-cased')
        return sum(scores['f1']) / len(scores['f1'])