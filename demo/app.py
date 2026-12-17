import os
from pathlib import Path
import pandas as pd
import streamlit as st
from inference import FeedbackEngine

st.set_page_config(page_title='Feedback Intelligence',layout='wide')
st.title('Customer Feedback Intelligence')
st.caption('Egyptian Arabic • English • Mixed language | Fine-tuned XLM-R | Local inference')
root=Path(os.environ.get('NLP_MODEL_DIR',str(Path.home()/'NLP-Project'/'model'))).expanduser()

@st.cache_resource
def load_model(path):
    return FeedbackEngine(path)

try:
    engine=load_model(str(root))
except Exception as exc:
    st.error(f'Model could not load from {root}: {exc}')
    st.info('Verify your exported model files and their SHA-256 checksums. No replacement model is used.')
    st.stop()

st.sidebar.success(f'Local model loaded ({engine.device})')
st.sidebar.caption(f'Aspect threshold: {engine.threshold:.2f}')
single,batch,evaluation=st.tabs(['Analyze feedback','Batch insights','Evaluation'])
with single:
    example=st.selectbox('Example',['Write your own','القهوة حلوة بس الخدمة بطيئة','The place was dirty','الstaff محترمين والجو nice'])
    text=st.text_area('Customer comment',value='' if example=='Write your own' else example,key='comment_'+example,max_chars=4000)
    if st.button('Analyze',type='primary'):
        if not text.strip(): st.warning('Enter a comment first.')
        else:
            r=engine.analyze(text)
            a,b,c=st.columns(3)
            a.metric('Sentiment',r['sentiment'].title())
            b.metric('Model score',f"{r['sentiment_score']:.1%}")
            c.metric('Detected topics',len(r['aspects']))
            st.write('**Topics:** '+(', '.join(x.replace('_',' ').title() for x in r['aspects']) or 'None above threshold'))
            l,rr=st.columns(2)
            l.subheader('Sentiment scores')
            l.bar_chart(pd.Series(r['sentiment_scores'],name='score'))
            rr.subheader('Aspect scores')
            rr.bar_chart(pd.Series(r['aspect_scores'],name='score'))
            if r['review_suggested']: st.warning('Human review suggested.')
            st.subheader('Suggested corrective actions')
            for action in r['suggested_actions']: st.write('• '+action)
            if not r['suggested_actions']: st.caption('No corrective action suggested.')
            st.json(r,expanded=False)
with batch:
    st.write('Upload a CSV containing a text column. Use synthetic or de-identified feedback only. Maximum 200 comments.')
    upload=st.file_uploader('Feedback CSV',type=['csv'])
    if upload and st.button('Analyze CSV'):
        try:
            df=pd.read_csv(upload)
            if 'text' not in df.columns or len(df)>200: raise ValueError('Expected a text column and at most 200 rows.')
            rows=[engine.analyze(str(t)[:4000]) for t in df.text.dropna() if str(t).strip()]
            st.session_state['batch_results']=rows
        except Exception as exc: st.error(str(exc))
    rows=st.session_state.get('batch_results',[])
    if rows:
        df=pd.DataFrame(rows)
        st.metric('Comments analyzed',len(df))
        st.bar_chart(df.sentiment.value_counts())
        topics=df[df.sentiment.isin(['mixed','negative'])].explode('aspects').aspects.value_counts()
        st.subheader('Topics mentioned in negative or mixed comments')
        st.bar_chart(topics)
        st.dataframe(df[['text','sentiment','sentiment_score','aspects','review_suggested','suggested_actions']],hide_index=True)
        st.download_button('Download predictions',df.to_csv(index=False),'feedback_predictions.csv','text/csv')
with evaluation:
    st.caption('Measured synthetic test and separately authored challenge results; not real-world accuracy.')
    path=root/'model_comparison.csv'
    if path.exists():
        st.caption('Measured results bundled with this exported model.')
    else:
        path=Path(__file__).resolve().parents[1]/'feedback_artifacts'/'model_comparison.csv'
        st.warning('Historical December 12 results — reference only; may not describe the model currently loaded.')
    if path.exists():
        df=pd.read_csv(path)
        st.dataframe(df,hide_index=True)
        st.bar_chart(df[df.split=='test'].set_index('model')[['sentiment_accuracy','sentiment_macro_f1','aspect_micro_f1']])
st.caption('Aspect predictions identify mentioned topics, not topic-level sentiment. Scores are not calibrated confidence. Suggestions require human review; no customer outreach is performed.')

