"""Local inference using the exact exported two-head XLM-R model."""
import json
import re
import unicodedata
from pathlib import Path
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

ACTIONS={'product_quality':'Review product preparation and quality checks','staff_service':'Review service training and customer handling','waiting_time':'Investigate queue and order preparation delays','pricing':'Review pricing and value perception','cleanliness':'Inspect cleaning procedures','loyalty_rewards':'Check reward rules and loyalty transaction issues','ambience':'Review seating, music and atmosphere'}

def normalize(text):
    text=unicodedata.normalize('NFKC',str(text))
    text=re.sub(r'[\u200b-\u200f\ufeff]','',text)
    text=re.sub(r'ـ','',text)
    return re.sub(r'\s+',' ',text).strip()

class JointFeedback(nn.Module):
    def __init__(self,encoder_path,sentiments,aspects):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(encoder_path,local_files_only=True)
        d=self.encoder.config.hidden_size
        self.dropout=nn.Dropout(.2)
        self.sentiment=nn.Linear(d,len(sentiments))
        self.aspects=nn.Linear(d,len(aspects))

    def forward(self,**x):
        h=self.dropout(self.encoder(**x).last_hidden_state[:,0,:])
        return self.sentiment(h),self.aspects(h)

class FeedbackEngine:
    def __init__(self,root):
        root=Path(root)
        self.contract=json.loads((root/'contract.json').read_text())
        if self.contract['normalization']!='nfkc-whitespace-v1':
            raise ValueError('Unsupported normalization contract')
        self.sentiments=self.contract['sentiments']
        self.aspects=self.contract['aspects']
        self.threshold=float(self.contract['aspect_threshold'])
        self.device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.tokenizer=AutoTokenizer.from_pretrained(root/'tokenizer',local_files_only=True,use_fast=True)
        self.model=JointFeedback(root/'encoder',self.sentiments,self.aspects)
        heads=torch.load(root/'heads.pt',map_location='cpu',weights_only=True)
        self.model.sentiment.load_state_dict(heads['sentiment'])
        self.model.aspects.load_state_dict(heads['aspects'])
        self.model.to(self.device).eval()

    def analyze(self,text):
        clean=normalize(text)
        if not clean: raise ValueError('Feedback cannot be empty')
        x=self.tokenizer([clean],padding=True,truncation=True,max_length=self.contract['max_length'],return_tensors='pt')
        with torch.inference_mode():
            u,v=self.model(**{k:t.to(self.device) for k,t in x.items()})
            s=u.softmax(-1)[0].cpu().tolist()
            a=v.sigmoid()[0].cpu().tolist()
        sentiment=self.sentiments[max(range(len(s)),key=s.__getitem__)]
        aspects=[k for k,p in zip(self.aspects,a) if p>=self.threshold]
        return {'text':text,'sentiment':sentiment,'sentiment_score':max(s),'sentiment_scores':dict(zip(self.sentiments,s)),'aspects':aspects,'aspect_scores':dict(zip(self.aspects,a)),'review_suggested':max(s)<.65 or not aspects or sentiment=='mixed','suggested_actions':[ACTIONS[k] for k in aspects] if sentiment in ('negative','mixed') else []}
