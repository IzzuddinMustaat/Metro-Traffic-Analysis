"""CCS4600 Task 5 — Streamlit dashboard using the existing Task 2-4 outputs."""
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title='I-94 | Metro Traffic Analytics', page_icon='🚘', layout='wide')
DATA = Path(__file__).resolve().parent / 'data'
BLUE, ORANGE, TEAL, GREY = '#2463A5', '#C76B28', '#147D83', '#9BAAB9'
ORDER = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

@st.cache_data
def load_data():
    traffic, predictions, metrics, importance = [pd.read_csv(DATA / f'{name}.csv') for name in ('Traffic','Predictions','ModelMetrics','FeatureImportance')]
    # The two record_id columns are independent row numbers, not join keys.
    return traffic, predictions, metrics, importance

try:
    t, p, m, imp = load_data()
except (FileNotFoundError, ValueError) as exc:
    st.error(f'Cannot load dashboard data. Extract the complete ZIP and keep the data folder beside dashboard_app.py. Details: {exc}')
    st.stop()

def style(fig, height=330):
    fig.update_layout(template='plotly_white', height=height, margin=dict(l=12,r=16,t=48,b=12), title_font_size=17,
                      font=dict(family='Arial, sans-serif',size=12,color='#25384B'),
                      legend=dict(orientation='h',y=-0.20,x=0), hoverlabel=dict(namelength=-1))
    return fig

def show(container, fig, key, height=330):
    container.plotly_chart(style(fig,height), use_container_width=True, key=key,
                           config={'displaylogo':False, 'responsive':True})

st.caption('UNIVERSITI PUTRA MALAYSIA  /  CSC4600 DATA MINING  /  TASK 5')
st.title('I-94 westbound traffic peaks at 16:00')
st.markdown('Historical traffic patterns and model evaluation for a **MnDOT traffic operations manager**. Time of day is the leading prediction driver.')
st.caption('Minneapolis–St Paul · October 2012 – September 2018 · Historical observations, not live traffic')

with st.sidebar:
    st.header('Descriptive filters')
    st.caption('These selections update the four descriptive charts and KPI cards only.')
    day = st.selectbox('Day type', ['All','Weekday','Weekend'])
    weather = st.selectbox('Weather group', ['All'] + sorted(t.weather.unique().tolist()))
    st.divider()
    st.markdown('**About this project**')
    st.write('Ryan Iqbal Hermawan (226745)\n\nMuhammad Izzuddin bin Mohd Mustaat (228798)')
    st.caption('Source: UCI Metro Interstate Traffic Volume (CC BY 4.0).')

view1, view2 = st.tabs(['01  Descriptive analytics','02  Predictive analytics'])
with view1:
    d = t.copy()
    if day != 'All':
        d = d[d.day_type.eq(day)]
    if weather != 'All':
        d = d[d.weather.eq(weather)]
    st.subheader('Observed traffic demand')
    st.caption(f'Selection: {day} days · {weather} weather')
    if d.empty:
        st.warning('No records match these filters. Choose another combination.')
    else:
        hourly = d.groupby('hour',as_index=False).actual.mean()
        peak = hourly.loc[hourly.actual.idxmax()]
        k = st.columns(4)
        k[0].metric('Records',f'{len(d):,}')
        k[1].metric('Mean vehicles/hour',f'{d.actual.mean():,.1f}')
        k[2].metric('Peak hour',f'{int(peak.hour):02d}:00')
        k[3].metric('High-volume records',f'{d.level.eq("High").mean():.1%}')
        st.info(f'Within this selection, the busiest hour is {int(peak.hour):02d}:00, averaging {peak.actual:,.0f} vehicles/hour.')
        l,r = st.columns(2)
        fig=px.line(hourly,x='hour',y='actual',markers=True,title='Mean traffic volume by hour',labels={'actual':'Mean vehicles/hour','hour':'Hour of day'},color_discrete_sequence=[BLUE])
        fig.update_xaxes(dtick=3,range=[0,23]); fig.update_yaxes(rangemode='tozero')
        show(l,fig,'hourly')
        byday=d.groupby(['day','day_name'],as_index=False).actual.mean().sort_values('day')
        fig=px.bar(byday,x='day_name',y='actual',title='Mean traffic volume by day',labels={'day_name':'Day of week','actual':'Mean vehicles/hour'},category_orders={'day_name':ORDER},color_discrete_sequence=[BLUE])
        fig.update_yaxes(rangemode='tozero'); show(r,fig,'day')
        l,r=st.columns(2)
        byweather=d.groupby('weather',as_index=False).actual.mean().sort_values('actual',ascending=False)
        fig=px.bar(byweather,x='weather',y='actual',title='Mean traffic volume by weather',labels={'actual':'Mean vehicles/hour','weather':'Weather group'},color_discrete_sequence=[TEAL]); fig.update_yaxes(rangemode='tozero'); show(l,fig,'weather')
        count=d.level.value_counts().rename_axis('level').reset_index(name='records')
        fig=px.pie(count,names='level',values='records',hole=.52,title='Traffic-level composition',color='level',color_discrete_map={'Low':TEAL,'Medium':'#7799B4','High':ORANGE}); fig.update_traces(textinfo='label+percent',textposition='inside'); fig.update_layout(showlegend=False); show(r,fig,'level')
        st.caption('Traffic levels use the quantile bins from Task 2. Weather groups reflect retained indicators; Other combines removed rare categories. Counts describe observations, not unique timestamps.')

with view2:
    st.subheader('Decision Tree regression — held-out evaluation')
    st.caption(f'Fixed test set: {len(p):,} records. Descriptive slicers do not change model metrics. No model retraining is required to open this dashboard.')
    tree=m.loc[m.model.eq('Decision Tree')].iloc[0]
    base=m.loc[m.model.eq('Mean Baseline')].iloc[0]
    reduction=100*(1-tree.MAE/base.MAE)
    k=st.columns(4)
    k[0].metric('MAE (vehicles/hour)',f'{tree.MAE:,.2f}')
    k[1].metric('RMSE (vehicles/hour)',f'{tree.RMSE:,.2f}')
    k[2].metric('R²',f'{tree.R2:.4f}')
    k[3].metric('Baseline MAE',f'{base.MAE:,.2f}')
    st.info(f'Decision Tree reduces mean absolute error by {reduction:.2f}% compared with the mean baseline. R² is not classification accuracy.')
    hourly=p.groupby('hour',as_index=False)[['actual','predicted']].mean()
    l,r=st.columns(2)
    fig=go.Figure()
    fig.add_scatter(x=hourly.hour,y=hourly.actual,name='Actual',mode='lines+markers',line=dict(color=BLUE,width=3))
    fig.add_scatter(x=hourly.hour,y=hourly.predicted,name='Predicted',mode='lines+markers',line=dict(color=ORANGE,dash='dash',width=3))
    fig.update_layout(title='Actual vs predicted mean by hour',xaxis_title='Hour of day',yaxis_title='Mean vehicles/hour'); fig.update_yaxes(rangemode='tozero'); fig.update_xaxes(dtick=3,range=[0,23]); show(l,fig,'pred_hour',365)
    sample=p[p.scatter_sample.astype(str).str.lower().eq('true')]
    fig=px.scatter(sample,x='actual',y='predicted',title=f'Actual vs predicted ({len(sample):,} test records)',opacity=.45,labels={'actual':'Actual vehicles/hour','predicted':'Predicted vehicles/hour'},color_discrete_sequence=[BLUE])
    lim=max(p.actual.max(),p.predicted.max())*1.03
    fig.add_trace(go.Scatter(x=[0,lim],y=[0,lim],mode='lines',name='Perfect prediction',line={'dash':'dash','color':ORANGE}))
    fig.update_xaxes(range=[0,lim]); fig.update_yaxes(range=[0,lim]); show(r,fig,'scatter',365)
    l,r=st.columns(2)
    q=imp.nlargest(6,'importance').sort_values('importance').assign(percent=lambda x:x.importance*100)
    fig=px.bar(q,x='percent',y='feature',orientation='h',title='Leading Decision Tree drivers',labels={'percent':'Importance (%)','feature':'Feature'},color_discrete_sequence=[TEAL]); fig.update_xaxes(range=[0,100]); show(l,fig,'importance')
    fig=px.bar(m,x='model',y='MAE',title='Model MAE comparison',labels={'model':'Model','MAE':'MAE (vehicles/hour)'},color='model',color_discrete_map={x:(TEAL if x=='Decision Tree' else GREY) for x in m.model},text_auto='.0f'); fig.update_layout(showlegend=False); fig.update_yaxes(rangemode='tozero'); show(r,fig,'model')
    at16=hourly.loc[hourly.hour.eq(16)].iloc[0]
    st.markdown(f'**Peak-hour comparison:** At 16:00, actual test-set mean = {at16.actual:,.1f} and predicted mean = {at16.predicted:,.1f} vehicles/hour. The model underestimates the peak by {at16.actual-at16.predicted:,.1f} vehicles/hour.')
    with st.expander('Full model results and paired predictions'):
        st.dataframe(m.round(4),hide_index=True,use_container_width=True)
        st.dataframe(p[['date_time','hour','actual','predicted','absolute_error']].head(100).round(2),hide_index=True,use_container_width=True)
        st.download_button('Download all paired predictions (CSV)',p.to_csv(index=False),'Metro_Traffic_Test_Predictions.csv','text/csv')
    st.caption('Hourly means use all held-out records; scatter uses the stored 1,000-record sample. The comparison is not a future forecast.')

st.divider()
st.markdown('**Recommended action:** Prioritise afternoon monitoring and evaluate overnight maintenance windows. Validate against later periods before operational deployment.')
st.caption('Source: Hogue (2019), UCI Metro Interstate Traffic Volume · doi.org/10.24432/C5X60B. One detector; repeated timestamps may cross random train/test splits. Task 2/3 retain 11 sensor anomalies that Task 4 excludes.')
