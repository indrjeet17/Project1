# Flask 4 Bucket Dashboard - Fixed Version

## Run
```bash
cd flask_dashboard_fixed
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Fixed
- 3-4 small charts per dashboard page
- Fixed chart-card height: 320px
- No moving carousel / auto-scroll chart section
- Real dataset columns only
- APIs return KPIs, charts, columns used, and shape
- IMDB prediction tested with sample row
- Social prediction uses final_modified_dataset.csv and creates compatible model if uploaded best_model.pkl has version mismatch
