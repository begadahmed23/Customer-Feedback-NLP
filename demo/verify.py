import json
import math
import os
from pathlib import Path
from inference import FeedbackEngine

root=Path(os.environ.get('NLP_MODEL_DIR',str(Path.home()/'NLP-Project'/'model')))
engine=FeedbackEngine(root)
for text in ['القهوة حلوة بس الخدمة بطيئة','The place was dirty','الstaff محترمين والجو nice']:
    r=engine.analyze(text)
    assert abs(sum(r['sentiment_scores'].values())-1)<1e-5
    assert all(0<=x<=1 for x in r['aspect_scores'].values())
    assert r['sentiment'] in engine.sentiments
    print(text, '=>', r['sentiment'], r['aspects'])
print('PASS: exported model loads and produces valid predictions')
probe_file=root/'reload_probes.json'
if probe_file.exists():
    reference=json.loads(probe_file.read_text(encoding='utf-8'))
    for i,text in enumerate(reference['texts']):
        result=engine.analyze(text)
        for key,labels in [('sentiment_scores',engine.sentiments),('aspect_scores',engine.aspects)]:
            expected=reference[key][i]
            assert len(expected)==len(labels)
            for label,score in zip(labels,expected):
                assert math.isclose(result[key][label],score,rel_tol=0,abs_tol=.002), (i,key,label)
    print('PASS: local scores match saved Colab reference within 0.002')
else:
    print('NOTE: legacy export does not contain reference scores; only shape/range checks were performed.')
