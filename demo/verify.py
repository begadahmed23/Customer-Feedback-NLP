import os
from pathlib import Path
from inference import FeedbackEngine

engine=FeedbackEngine(Path(os.environ.get('NLP_MODEL_DIR',str(Path.home()/'NLP-Project'/'model'))))
for text in ['القهوة حلوة بس الخدمة بطيئة','The place was dirty','الstaff محترمين والجو nice']:
    r=engine.analyze(text)
    assert abs(sum(r['sentiment_scores'].values())-1)<1e-5
    assert all(0<=x<=1 for x in r['aspect_scores'].values())
    assert r['sentiment'] in engine.sentiments
    print(text, '=>', r['sentiment'], r['aspects'])
print('PASS: exported model loads and produces valid predictions')
