"""Preserve V15.1 questions and one deterministic answer-prediction position."""
from methods.stripv15_1.data import positions,prepare as prepare_v151

def prepare(tokenizer,task,tokens=64000,seed=0,selection_options=64):
    guide,manifest=prepare_v151(tokenizer,task,tokens,seed,selection_options)
    guide.position_samples=[(positions(labels,j),1) for j,(_,labels,_) in enumerate(guide.records)]
    return guide,manifest
