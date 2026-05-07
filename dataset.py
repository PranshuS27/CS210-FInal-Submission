import os
from dotenv import load_dotenv
load_dotenv()
import pandas as pd
import numpy as np
import difflib

crashes_file = "Data/NJ Traffic Fatalities - Crashes 2006-2024 - 2026-01-02.csv"
vehicles_file = "Data/NJ Traffic Fatalities - Vehicles 2006-2024 - 2026-01-02.csv"
people_file = "Data/NJ Traffic Fatalities - People 2006-2024 - 2026-01-02.csv"
active_closed_file = "Data/NJ Traffic Fatalities - Active and Closed - 2026-03-13.csv"
historic_file = "Data/NJ Traffic Fatalities - Historic - 2026-03-13.csv"

output_file = "model_dataset.csv"


def convert_xlsx_to_csv_if_missing(csv_path):
    if os.path.exists(csv_path):
        return csv_path

    xlsx_path = os.path.splitext(csv_path)[0] + ".xlsx"
    if os.path.exists(xlsx_path):
        df = pd.read_excel(xlsx_path)
        df.to_csv(csv_path, index=False)
        return csv_path

    return csv_path


# Ensure the CSVs exist (convert from XLSX if needed)
crashes_file = convert_xlsx_to_csv_if_missing(crashes_file)
vehicles_file = convert_xlsx_to_csv_if_missing(vehicles_file)
people_file = convert_xlsx_to_csv_if_missing(people_file)
active_closed_file = convert_xlsx_to_csv_if_missing(active_closed_file)
historic_file = convert_xlsx_to_csv_if_missing(historic_file)

crashes = pd.read_csv(crashes_file)
vehicles = pd.read_csv(vehicles_file)
people = pd.read_csv(people_file)
active_closed = pd.read_csv(active_closed_file)
historic = pd.read_csv(historic_file)

def clean_columns(df):
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    return df

crashes = clean_columns(crashes)
vehicles = clean_columns(vehicles)
people = clean_columns(people)


def parse_hour(t):
    try:
        s = str(t).lower()
        if '-' in s:
            hour_part = s.split('-')[0]
            hour = int(hour_part)
        elif ':' in s:
            hour = int(s.split(':')[0])
        else:
            hour = int(s)
        return hour
    except:
        return np.nan

crashes["hour"] = crashes["time"].apply(parse_hour)

crashes["hour"] = pd.to_numeric(crashes["hour"], errors='coerce')
crashes["is_night"] = crashes["hour"].apply(
    lambda x: 1 if pd.notnull(x) and isinstance(x, (int, float, np.integer, np.floating)) and (x < 6 or x >= 20) else 0
)

crashes["is_weekend"] = crashes["month_of_date"].astype(str)


vehicles["is_motorcycle"] = vehicles["vehicle_type"].str.contains(
    "motorcycle", case=False, na=False
).astype(int)

vehicles["is_truck"] = vehicles["vehicle_type"].str.contains(
    "truck", case=False, na=False
).astype(int)

vehicle_features = vehicles.groupby("accident_id").agg({
    "vehicle_id": "count",
    "is_motorcycle": "max",
    "is_truck": "max",
    "fatalities_onboard": lambda x: pd.to_numeric(x, errors='coerce').sum()
}).reset_index()
vehicle_features = vehicle_features.rename(columns={
    "vehicle_id": "num_vehicles",
    "is_motorcycle": "motorcycles_present",
    "is_truck": "trucks_present"
})


people["age"] = pd.to_numeric(people["age"], errors='coerce')
people["blood_alcohol_value"] = pd.to_numeric(people["blood_alcohol_value"], errors='coerce')

people["young_driver"] = (
    (people["age"] <= 25) &
    (people["involvement"].str.contains("Driver", na=False))
).astype(int)

people["seatbelt_used"] = people["safety_equip_used"].str.contains(
    "belt|helmet", case=False, na=False
).astype(int)

people["alcohol_positive"] = (people["blood_alcohol_value"] > 0.08).astype(int)

people_features = people.groupby("accident_id").agg(
    num_people=("person_id", "count"),
    mean_age=("age", "mean"),
    young_driver_present=("young_driver", "max"),
    seatbelt_rate=("seatbelt_used", "mean"),
    alcohol_involved=("alcohol_positive", "max")
).reset_index()


dataset = crashes.merge(vehicle_features, on="accident_id", how="left")
dataset = dataset.merge(people_features, on="accident_id", how="left")

dataset['fatal_crash'] = (pd.to_numeric(dataset['fatalities_onboard'], errors='coerce').fillna(0) > 0).astype(int)


dataset.fillna({
    "num_vehicles": 1,
    "num_people": 1,
    "motorcycles_present": 0,
    "trucks_present": 0,
    "young_driver_present": 0,
    "seatbelt_rate": 0,
    "alcohol_involved": 0
}, inplace=True)


try:
    from fetch_socioeconomic_municipality import fetch_places, normalize_municipality, normalize_county
except Exception:
    fetch_places = None
    normalize_municipality = None
    normalize_county = None

municipality_socio = None
if fetch_places is not None:
    try:
        municipality_socio = fetch_places(state_fips='34', api_key=os.environ.get('CENSUS_API_KEY'))
    except Exception as e:
        print('Failed to fetch municipality socioeconomic data via Census library:', e)

if municipality_socio is None:
    place_csv = 'Data/municipality_socioeconomic_places.csv'
    if os.path.exists(place_csv):
        municipality_socio = pd.read_csv(place_csv)

if municipality_socio is not None:
    if normalize_municipality is None:
        def normalize_municipality(s):
            import re
            if pd.isna(s):
                return ''
            s = str(s).lower()
            s = re.sub(r"[^\w\s]", "", s)
            s = re.sub(r"\b(township|twp|twsp|tws|borough|boro|bor|city|town|village|cdp)\b", "", s)
            s = ' '.join(s.split())
            return s.strip()

    if normalize_county is None:
        def normalize_county(s):
            import re
            if pd.isna(s):
                return ''
            s = str(s).lower()
            s = re.sub(r"[^\w\s]", "", s)
            s = re.sub(r"\bcounty\b", "", s)
            s = ' '.join(s.split())
            return s.strip()

    dataset['municipality_norm'] = dataset['municipality'].apply(normalize_municipality)
    dataset['county_norm'] = dataset['county'].apply(normalize_county)

    if 'municipality' in municipality_socio.columns:
        municipality_socio['municipality_norm'] = municipality_socio['municipality'].apply(normalize_municipality).astype(str)
    elif 'place' in municipality_socio.columns:
        municipality_socio['municipality_norm'] = municipality_socio['place'].apply(normalize_municipality).astype(str)
    elif 'place_norm' in municipality_socio.columns:
        municipality_socio['municipality_norm'] = municipality_socio['place_norm'].astype(str)
    else:
        municipality_socio['municipality_norm'] = ''

    if 'county' in municipality_socio.columns:
        municipality_socio['county_norm'] = municipality_socio['county'].apply(normalize_county).astype(str)
    else:
        municipality_socio['county_norm'] = ''

    municipality_socio = municipality_socio.fillna('')
    socio_composites = set(tuple(x) for x in municipality_socio[['municipality_norm', 'county_norm']].drop_duplicates().apply(tuple, axis=1).tolist())
    muni_groups = municipality_socio.groupby('municipality_norm')
    muni_best = {}
    for name, g in muni_groups:
        if 'population' in g.columns:
            best = g.loc[pd.to_numeric(g['population'], errors='coerce').fillna(0).idxmax()]
        else:
            best = g.iloc[0]
        muni_best[name] = (best['municipality_norm'], best['county_norm'])

    socio_munis = list(muni_best.keys())

    def token_overlap(a, b):
        sa = set(a.split())
        sb = set(b.split())
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / len(sa | sb)

    mapping = {}
    methods = {}
    scores = {}

    uniques = [n for n in dataset['municipality_norm'].unique() if n]
    for name in uniques:
        county = dataset.loc[dataset['municipality_norm'] == name, 'county_norm'].iloc[0]
        if (name, county) in socio_composites:
            mapping[(name, county)] = (name, county)
            methods[(name, county)] = 'composite_exact'
            scores[(name, county)] = 1.0
            continue

        if name in muni_best:
            mapping[(name, county)] = muni_best[name]
            methods[(name, county)] = 'municipality_exact'
            scores[(name, county)] = 0.99
            continue

        candidates = difflib.get_close_matches(name, socio_munis, n=3, cutoff=0.55)
        best_score = 0.0
        best_candidate = None
        for cand in candidates:
            seq = difflib.SequenceMatcher(None, name, cand).ratio()
            tok = token_overlap(name, cand)
            combined = 0.65 * seq + 0.35 * tok
            if combined > best_score:
                best_score = combined
                best_candidate = cand

        if best_candidate and best_score >= 0.62:
            mapping[(name, county)] = muni_best[best_candidate]
            methods[(name, county)] = 'fuzzy_municipality'
            scores[(name, county)] = best_score

    def apply_map(row):
        key = (row['municipality_norm'], row['county_norm'])
        if key in mapping:
            m, c = mapping[key]
            return pd.Series({'municipality_norm_matched': m, 'county_norm_matched': c, 'match_method': methods.get(key, ''), 'match_score': scores.get(key, 0.0)})
        return pd.Series({'municipality_norm_matched': '', 'county_norm_matched': '', 'match_method': '', 'match_score': 0.0})

    mapped = dataset.apply(apply_map, axis=1)
    dataset = pd.concat([dataset, mapped], axis=1)

    dataset = dataset.merge(municipality_socio, left_on=['municipality_norm_matched', 'county_norm_matched'], right_on=['municipality_norm', 'county_norm'], how='left', suffixes=('', '_socio'))

    remaining = dataset['median_household_income'].isna() if 'median_household_income' in dataset.columns else dataset['municipality_y'].isna()
    if remaining.any():
        if 'municipality_norm' in municipality_socio.columns:
            agg_funcs = {}
            if 'median_household_income' in municipality_socio.columns:
                agg_funcs['median_household_income'] = lambda x: pd.to_numeric(x, errors='coerce').median(skipna=True)
            if 'poverty_rate' in municipality_socio.columns:
                agg_funcs['poverty_rate'] = lambda x: pd.to_numeric(x, errors='coerce').median(skipna=True)
            if 'population' in municipality_socio.columns:
                agg_funcs['population'] = lambda x: pd.to_numeric(x, errors='coerce').sum()

            if agg_funcs:
                socio_group = municipality_socio.groupby('municipality_norm').agg(agg_funcs).reset_index().set_index('municipality_norm')
                for col in ['median_household_income', 'poverty_rate', 'population']:
                    if col in socio_group.columns:
                        dataset.loc[remaining, col] = dataset.loc[remaining, 'municipality_norm'].map(socio_group[col])

    map_rows = []
    for (m, c), matched in mapping.items():
        map_rows.append({
            'municipality_norm': m,
            'county_norm': c,
            'matched_municipality_norm': matched[0],
            'matched_county_norm': matched[1],
            'method': methods.get((m, c), ''),
            'score': scores.get((m, c), 0.0)
        })
    map_df = pd.DataFrame(map_rows)
    os.makedirs('Data', exist_ok=True)
    map_df.to_csv('Data/municipality_match_map.csv', index=False)

    if 'median_household_income' in dataset.columns:
        dataset['median_household_income'] = pd.to_numeric(dataset['median_household_income'], errors='coerce')
        dataset['median_household_income'] = dataset['median_household_income'].fillna(dataset['median_household_income'].median(skipna=True))
    if 'poverty_rate' in dataset.columns:
        dataset['poverty_rate'] = pd.to_numeric(dataset['poverty_rate'], errors='coerce')
        dataset['poverty_rate'] = dataset['poverty_rate'].fillna(dataset['poverty_rate'].median(skipna=True))
else:
    print('Municipality socioeconomic data not available; continuing without it')

dataset.drop(columns=["accident_id"], inplace=True)

dataset.to_csv(output_file, index=False)

print("Dataset saved to:", output_file)
print("Shape:", dataset.shape)