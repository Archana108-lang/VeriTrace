import os,requests,pandas as pd,streamlit as st
API=os.getenv('API_URL','http://localhost:8000')
st.title('VeriTrace Analytics')
try:
    ev=requests.get(API+'/evaluation',timeout=10).json(); t=ev['test']; a,b,c=st.columns(3); a.metric('Test recall',f"{t['recall']:.1%}"); b.metric('Test FPR',f"{t['fpr']:.1%}"); c.metric('Threshold',f"{ev['threshold']:.2f}")
    df=pd.DataFrame(requests.get(API+'/logs',timeout=10).json()); st.caption('Latest 200 transactions; test metrics use synthetic data.')
    if not df.empty:
        st.bar_chart(df.status.value_counts()); st.dataframe(df); id=st.selectbox('Review transaction',df.id); label=st.radio('Confirmed outcome',[0,1]);
        if st.button('Save feedback'): st.write(requests.post(f'{API}/feedback/{id}',json={'actual_fraud':label},timeout=10).json())
    if st.button('Refresh'): st.rerun()
except requests.RequestException as e: st.error(str(e))
