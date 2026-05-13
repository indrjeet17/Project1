
import os
import sys
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from flask import Flask, render_template, jsonify, request
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Required for the IMDB pickle because it was trained with this function.
TEXT_FEATURES_IMDB = ["Movie Name", "Serie Name", "Movie Type", "Director", "Actors", "Description"]
def combine_text_columns(data):
    data = pd.DataFrame(data, columns=TEXT_FEATURES_IMDB)
    return data.fillna("").astype(str).agg(" ".join, axis=1)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)

DATASETS = {
    "imdb": DATA_DIR / "imdb_database_20000_rows.csv",
    "social": DATA_DIR / "final_modified_dataset.csv",
    "music": DATA_DIR / "music.csv",
    "news": DATA_DIR / "news_numeric_dataset.csv",
}

_cache = {}

def load_df(name):
    if name not in _cache:
        _cache[name] = pd.read_csv(DATASETS[name])
    return _cache[name].copy()

def clean_num(s):
    return pd.to_numeric(s, errors="coerce")

def first_existing(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None

def kpis_for_df(df, score_candidates=None):
    score_col = first_existing(df, score_candidates or [])
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    value_col = score_col or (numeric_cols[0] if numeric_cols else None)
    if value_col:
        vals = clean_num(df[value_col])
        avg = round(float(vals.mean()), 2) if vals.notna().any() else 0
        high = round(float(vals.max()), 2) if vals.notna().any() else 0
        low = round(float(vals.min()), 2) if vals.notna().any() else 0
    else:
        avg = high = low = 0
    return {
        "Total Records": int(len(df)),
        "Average Value": avg,
        "Highest Value": high,
        "Lowest Value": low,
        "Columns": int(len(df.columns)),
        "Missing Values": int(df.isna().sum().sum()),
    }

def top_count_chart(df, col, title, limit=10):
    if not col or col not in df.columns:
        return None
    vc = df[col].fillna("Unknown").astype(str).value_counts().head(limit)
    return {"id": title.lower().replace(" ", "_"), "title": title, "type": "bar", "labels": vc.index.tolist(), "data": vc.values.astype(float).tolist(), "x": col, "y": "Count"}

def bar_mean_chart(df, cat, val, title, limit=10):
    if not cat or not val or cat not in df.columns or val not in df.columns:
        return None
    temp = df[[cat, val]].copy()
    temp[val] = clean_num(temp[val])
    g = temp.dropna().groupby(cat)[val].mean().sort_values(ascending=False).head(limit)
    return {"id": title.lower().replace(" ", "_"), "title": title, "type": "bar", "labels": [str(x) for x in g.index], "data": g.round(2).tolist(), "x": cat, "y": val}

def hist_chart(df, col, title, bins=18):
    if not col or col not in df.columns:
        return None
    vals = clean_num(df[col]).dropna()
    if vals.empty: return None
    counts, edges = np.histogram(vals, bins=bins)
    labels = [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(len(counts))]
    return {"id": title.lower().replace(" ", "_"), "title": title, "type": "bar", "labels": labels, "data": counts.astype(float).tolist(), "x": col, "y": "Frequency"}

def scatter_chart(df, xcol, ycol, title, limit=300):
    if not xcol or not ycol or xcol not in df.columns or ycol not in df.columns:
        return None
    temp = df[[xcol, ycol]].copy()
    temp[xcol] = clean_num(temp[xcol]); temp[ycol] = clean_num(temp[ycol])
    temp = temp.dropna().sample(min(limit, len(temp.dropna())), random_state=7) if len(temp.dropna()) else temp.dropna()
    data = [{"x": float(r[xcol]), "y": float(r[ycol])} for _, r in temp.iterrows()]
    return {"id": title.lower().replace(" ", "_"), "title": title, "type": "scatter", "data": data, "x": xcol, "y": ycol}

def line_mean_chart(df, xcol, ycol, title, limit=20):
    if not xcol or not ycol or xcol not in df.columns or ycol not in df.columns:
        return None
    temp=df[[xcol,ycol]].copy(); temp[ycol]=clean_num(temp[ycol])
    g=temp.dropna().groupby(xcol)[ycol].mean().sort_index().tail(limit)
    return {"id": title.lower().replace(" ", "_"), "title": title, "type":"line", "labels":[str(x) for x in g.index], "data":g.round(2).tolist(), "x":xcol, "y":ycol}

def pack_response(df, kpis, charts, columns_used, target=None):
    return jsonify({
        "dataset_shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": df.columns.tolist(),
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(exclude="number").columns.tolist(),
        "target_column": target,
        "columns_used": columns_used,
        "kpis": kpis,
        "charts": [c for c in charts if c]
    })

@app.route('/')
def index(): return render_template('index.html', title='Smart 4 Bucket Dashboard')
@app.route('/movie-analysis')
def movie_analysis(): return render_template('dashboard.html', title='IMDB Movie Analysis', api='/api/imdb-analysis', page='movie')
@app.route('/music-analysis')
def music_analysis(): return render_template('dashboard.html', title='Music Analysis', api='/api/music-analysis', page='music')
@app.route('/news-analysis')
def news_analysis(): return render_template('dashboard.html', title='News Analysis', api='/api/news-analysis', page='news')
@app.route('/final-analysis')
def final_analysis(): return render_template('dashboard.html', title='Social Media / Final Dataset Analysis', api='/api/social-analysis', page='social')
@app.route('/movie-predict')
def movie_predict_page(): return render_template('predict.html', title='Movie Score Prediction', mode='imdb')
@app.route('/second-predict')
def social_predict_page(): return render_template('predict.html', title='Social Media Engagement Prediction', mode='social')

@app.route('/api/imdb-analysis')
def api_imdb_analysis():
    df = load_df('imdb')
    charts = [
        bar_mean_chart(df, 'Movie Name', 'Score', 'Top 10 Movies by Score'),
        hist_chart(df, 'Score', 'Score Distribution'),
        scatter_chart(df, 'Number of Votes', 'Score', 'Votes vs Score'),
        bar_mean_chart(df, 'Movie Type', 'Score', 'Average Score by Movie Type'),
    ]
    cols=['Movie Name','Score','Number of Votes','Movie Revenue (M$)','Metascore','Time Duration (min)','Movie Type','Restriction']
    return pack_response(df, kpis_for_df(df, ['Score']), charts, [c for c in cols if c in df.columns], 'Score')

@app.route('/api/music-analysis')
def api_music_analysis():
    df=load_df('music')
    charts=[
        bar_mean_chart(df, 'track_name', 'popularity', 'Top 10 Songs by Popularity'),
        top_count_chart(df, 'genre', 'Genre Distribution'),
        scatter_chart(df, 'energy', 'danceability', 'Energy vs Danceability'),
        line_mean_chart(df, 'tempo', 'popularity', 'Tempo-wise Popularity Trend')
    ]
    return pack_response(df, kpis_for_df(df, ['popularity']), charts, ['track_name','artist_name','genre','energy','tempo','danceability','popularity'], 'popularity')

@app.route('/api/news-analysis')
def api_news_analysis():
    df=load_df('news')
    charts=[
        hist_chart(df, 'headline_length', 'Headline Length Distribution'),
        hist_chart(df, 'description_length', 'Description Length Distribution'),
        hist_chart(df, 'headline_word_count', 'Word Count Distribution'),
        top_count_chart(df, 'category_encoded', 'Category Encoded Count')
    ]
    return pack_response(df, kpis_for_df(df, ['headline_length']), charts, ['headline_length','description_length','headline_word_count','description_word_count','category_encoded'], None)

@app.route('/api/social-analysis')
def api_social_analysis():
    df=load_df('social')
    charts=[
        hist_chart(df, 'Likes', 'Likes Distribution'),
        hist_chart(df, 'Shares', 'Shares Distribution'),
        hist_chart(df, 'Comments', 'Comments Distribution'),
        bar_mean_chart(df, 'Platform', 'Views', 'Platform-wise Average Views') or top_count_chart(df, 'Content_Type', 'Post Type Count')
    ]
    return pack_response(df, kpis_for_df(df, ['Views','Likes']), charts, ['Views','Likes','Shares','Comments','Platform','Content_Type','Region','Engagement_Level'], 'Engagement_Level')

def percent_message(value, scale=10):
    try:
        pct = float(value) / scale * 100
    except Exception:
        pct = 0
    pct = max(0, min(100, pct))
    if pct >= 80: msg='Excellent'
    elif pct >= 60: msg='Good'
    elif pct >= 40: msg='Average'
    else: msg='Poor'
    return round(pct,2), msg

def load_imdb_model():
    # The pickle references combine_text_columns from __main__.
    # This makes loading work both with `python app.py` and Flask imports/test client.
    import __main__
    setattr(__main__, 'combine_text_columns', combine_text_columns)
    return joblib.load(MODEL_DIR/'best_imdb_score_model.pkl')

def sample_imdb_input():
    df=load_df('imdb').drop(columns=['Score'], errors='ignore')
    row=df.iloc[0:1].copy()
    return row

@app.route('/api/imdb-predict', methods=['GET','POST'])
def api_imdb_predict():
    model=load_imdb_model()
    if request.method=='GET':
        row=sample_imdb_input()
    else:
        data=request.get_json(force=True) or {}
        expected=list(getattr(model,'feature_names_in_', sample_imdb_input().columns))
        row=sample_imdb_input()
        for col in expected:
            if col in data and data[col] not in [None,'']:
                row.loc[row.index[0], col] = data[col]
        row=row[expected]
    pred=float(model.predict(row)[0])
    pct,msg=percent_message(pred,10)
    return jsonify({'predicted_value':round(pred,3),'percentage':pct,'message':msg,'model_inputs_used':row.iloc[0].to_dict()})

SOCIAL_FEATURES=['Platform','Content_Type','Region','Views','Likes','Shares','Comments']
SOCIAL_TARGET='Engagement_Level'
def train_or_load_social_model():
    fixed=MODEL_DIR/'social_model_fixed.pkl'
    if fixed.exists():
        return joblib.load(fixed), 'social_model_fixed.pkl'
    df=load_df('social')
    target = SOCIAL_TARGET if SOCIAL_TARGET in df.columns else 'Engagement_Level_Noisy'
    use=[c for c in SOCIAL_FEATURES if c in df.columns]
    train=df[use+[target]].dropna(subset=[target]).copy()
    # keep training fast but real
    train=train.sample(min(50000, len(train)), random_state=42)
    X=train[use]; y=train[target].astype(str)
    num=[c for c in use if pd.api.types.is_numeric_dtype(X[c])]
    cat=[c for c in use if c not in num]
    pre=ColumnTransformer([
        ('num', Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]), num),
        ('cat', Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]), cat)
    ])
    model=Pipeline([('preprocessor',pre),('model',RandomForestClassifier(n_estimators=80,max_depth=12,random_state=42,n_jobs=-1))])
    model.fit(X,y)
    joblib.dump({'pipeline':model,'features':use,'target':target}, fixed)
    return {'pipeline':model,'features':use,'target':target}, 'trained fallback from final_modified_dataset.csv'

def social_class_percentage(label):
    l=str(label).lower()
    if 'high' in l: return 90,'Excellent'
    if 'medium' in l or 'mid' in l: return 60,'Good'
    if 'low' in l: return 35,'Average'
    return 50,'Average'

@app.route('/api/social-predict', methods=['GET','POST'])
def api_social_predict():
    bundle, source = train_or_load_social_model()
    model=bundle['pipeline']; features=bundle['features']
    df=load_df('social')
    if request.method=='GET':
        row=df[features].dropna(how='all').iloc[0:1].copy()
    else:
        data=request.get_json(force=True) or {}
        row=df[features].dropna(how='all').iloc[0:1].copy()
        for col in features:
            if col in data and data[col] not in [None,'']:
                row.loc[row.index[0], col]=data[col]
    pred=str(model.predict(row)[0])
    pct,msg=social_class_percentage(pred)
    return jsonify({'predicted_value':pred,'percentage':pct,'message':msg,'model_inputs_used':row.iloc[0].to_dict(),'model_source':source})

@app.route('/api/debug-info')
def api_debug_info():
    out={}
    for name in DATASETS:
        df=load_df(name)
        out[name]={'shape':[int(df.shape[0]),int(df.shape[1])], 'columns':df.columns.tolist(), 'numeric_columns':df.select_dtypes(include='number').columns.tolist(), 'categorical_columns':df.select_dtypes(exclude='number').columns.tolist()}
    try:
        m=load_imdb_model(); out['imdb_model_features']=list(getattr(m,'feature_names_in_',[]))
    except Exception as e: out['imdb_model_error']=str(e)
    try:
        b,s=train_or_load_social_model(); out['social_model_features']=b['features']; out['social_model_source']=s
    except Exception as e: out['social_model_error']=str(e)
    return jsonify(out)

if __name__ == '__main__':
    print('Dataset inspection:')
    for name in DATASETS:
        df=load_df(name)
        print(f"{name}: shape={df.shape}")
        print('columns=', list(df.columns))
        print('numeric=', df.select_dtypes(include='number').columns.tolist())
        print('categorical=', df.select_dtypes(exclude='number').columns.tolist())
    app.run(debug=True)
