import pandas as pd

df = pd.read_csv('model_dataset.csv')
cs = df['cs_fips'].dropna().astype(str)
print('sample:', cs.unique()[:10])
print('unique count:', cs.nunique())
print('min/max:', cs.min(), cs.max())
print('lengths:', sorted(cs.apply(len).unique()))
