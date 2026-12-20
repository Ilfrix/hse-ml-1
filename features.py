# features.py
def extract_name_features(df):
    df = df.copy()
    owner_map = {
        'First Owner': 1, 'Second Owner': 2, 'Third Owner': 3,
        'Fourth & Above Owner': 4, 'Test Drive Car': 0,
    }
    df['year**2'] = df['year'] ** 2
    df['owner'] = df['owner'].map(owner_map)
    df['brand'] = df['name'].str.split().str[0]
    return df.drop(columns=['name'])