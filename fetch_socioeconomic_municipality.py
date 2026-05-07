import os
from dotenv import load_dotenv
load_dotenv()
import pandas as pd
from census import Census
import re


def normalize_municipality(s: str) -> str:
    """Normalize a municipality/place name for reliable joins.
    """
    if pd.isna(s):
        return ''
    s = str(s).lower()
    s = s.replace("'", '')
    s = s.replace('-', ' ')
    s = s.replace('.', '')
    s = ' '.join(s.split())
    s = re.sub(r"\b(township|twp|twsp|tws|borough|boro|bor|city|town|village|cdp)\b", '', s)
    s = ' '.join(s.split())
    return s.strip()


def normalize_county(s: str) -> str:
    """Normalize a county name for joins.
    """
    if pd.isna(s):
        return ''
    s = str(s).lower()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\bcounty\b", "", s)
    s = ' '.join(s.split())
    return s.strip()


def fetch_places(state_fips='34', year='2020', api_key=None):
    """Fetch ACS 5-year place (municipality) level data for a state using the census library.

    Returns a DataFrame with normalized municipality names and socioeconomic fields.
    """
    if api_key is None:
        api_key = os.environ.get('CENSUS_API_KEY')

    if api_key is None:
        raise RuntimeError('Census API key required via argument or CENSUS_API_KEY env var')

    c = Census(api_key)
    vars = ['B19013_001E', 'B17001_002E', 'B17001_001E', 'B01003_001E', 'NAME']
    rows = c.acs5.get(vars, {'for': 'county subdivision:*', 'in': f'state:{state_fips}'})
    df = pd.DataFrame(rows)

    df = df.rename(columns={
        'B19013_001E': 'median_household_income',
        'B17001_002E': 'poverty_count',
        'B17001_001E': 'poverty_total',
        'B01003_001E': 'population',
        'NAME': 'name'
    })
    df['median_household_income'] = pd.to_numeric(df['median_household_income'], errors='coerce')
    df['poverty_count'] = pd.to_numeric(df['poverty_count'], errors='coerce')
    df['poverty_total'] = pd.to_numeric(df['poverty_total'], errors='coerce')
    df['poverty_rate'] = df['poverty_count'] / df['poverty_total']

    name_col = None
    if 'name' in df.columns:
        name_col = 'name'
    elif 'NAME' in df.columns:
        name_col = 'NAME'

    if name_col is not None:
        parts = df[name_col].str.split(',')
        df['municipality'] = parts.str[0]
        df['county'] = parts.str[1].fillna('').str.replace('County', '', case=False, regex=False).str.strip()
    else:
        if 'county' in df.columns:
            df['county'] = df['county'].astype(str)
        else:
            df['county'] = ''
        if 'place' in df.columns:
            df['municipality'] = df['place'].astype(str)
        else:
            df['municipality'] = ''

    df['municipality_norm'] = df['municipality'].apply(normalize_municipality)
    df['county_norm'] = df['county'].apply(normalize_county)

    if 'state' in df.columns and 'county subdivision' in df.columns:
        df['cs_fips'] = df['state'].astype(str).str.zfill(2) + df['county subdivision'].astype(str).str.zfill(5)

    keep_cols = ['municipality', 'municipality_norm', 'county', 'county_norm', 'median_household_income', 'poverty_rate', 'population']
    if 'cs_fips' in df.columns:
        keep_cols.append('cs_fips')
    out = df[keep_cols].copy()
    return out


if __name__ == '__main__':
    import os
    key = os.environ.get('CENSUS_API_KEY')
    df = fetch_places(api_key=key)
    os.makedirs('Data', exist_ok=True)
    df.to_csv('Data/municipality_socioeconomic_places.csv', index=False)
    print('Saved', len(df), 'municipalities to Data/municipality_socioeconomic_places.csv')
