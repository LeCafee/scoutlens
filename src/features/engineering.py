import pandas as pd

standard_summary_cols = ['90s','Gls','Ast','PK','CrdY','CrdR','PrgC','PrgP','PrgR']
shooting_cols = ['Sh/90','G/Sh','Dist','FK','npxG/Sh','np:G-xG']
passing_cols = ['Cmp','Cmp%','PrgDist','TotDist','xA','PPA','CrsPA']
pass_types_cols = ['Live','Dead','TB','Sw','Crs','TI','CK','In']
creation_actions_cols = ['SCA90','GCA90','PassDead','TO','Fld','Def']
defensive_cols = ['TklW','Def 3rd','Mid 3rd','Att 3rd','Tkl%','Lost','Int','Clr','Err']
possession_cols = ['Touches','Carries','Rec','Att Pen','CPA','Succ%','Tkld%','Mis','Dis']

ALL_FEATURES = (
    standard_summary_cols
    + shooting_cols
    + passing_cols
    + pass_types_cols
    + creation_actions_cols
    + defensive_cols
    + possession_cols
)

columns_to_drop = [
    '90s',
    # --- Redundant Raw Components (Replaced by engineered ratios) ---
    'PrgDist',       # Replaced by PrgDist%
    'TotDist',       # Replaced by PrgDist%
    'PPA',           # Replaced by xA per PPA
    'CK',            # Replaced by CornerShare% and Inswing%
    'In',            # Replaced by Inswing%
    'Def 3rd',       # Replaced by Def3rd%
    'Mid 3rd',       # Replaced by Def3rd%
    
    # --- Raw Counts Replaced by /90 or Ratio Versions ---
    'Crs',           # Replaced by Crs/90
    'Touches',       # Replaced by Carries/Rec per Touch (Use Touches/90 instead)
    'Carries',       # Replaced by Carries per Touch
    'Rec',           # Replaced by Rec per Touch
    'Att Pen',       # Replaced by Att Pen/90
    'CPA',           # Replaced by CPA per Box Touch
    'Mis',           # Replaced by Mis/90
    'Dis',           # Replaced by Dis Ratio
    
    # --- Tactical Assignment / Team Noise Biases ---
    'Gls',           # Slipped in team-dominance bias (Rely on np:G-xG and Sh/90)
    'Ast',           # Team dependent (Rely on xA/90 and SCA90)
    'PK',            # Purely tactical penalty-taker assignment noise
    'TI',            # Throw-ins (Forces fullbacks into an artificial cluster)
    'Live',          # Extreme multicollinearity with passing volume/SCA
    'Dead',          # Overlaps heavily with corner/crossing metrics
    'PassDead',       # Redundant with Dead and CornerShare%

    'xA', 'Cmp', 'FK'
]

def drop_features(df:pd.DataFrame):
    df = df.drop(columns=columns_to_drop, errors='ignore')
    return df

def filter_features(df:pd.DataFrame):
    return df.loc[:, ALL_FEATURES]


def create_features(df:pd.DataFrame):
    df['PrgDist%'] = df['PrgDist'] / df['TotDist']
    df['Crs/90'] = df['Crs'] / df['90s']
    df['CornerShare%'] = df['CK'] / df['Crs']
    df['Inswing%'] = df['In'] / df['CK']
    df['xA/90'] = df['xA'] / df['90s']
    df['xA per PPA'] = df['xA'] / df['PPA']
    df['GCA per SCA'] = df['GCA90'] / df['SCA90']

    total_def = df['Def 3rd'] + df['Mid 3rd'] + df['Att 3rd']
    df['Def3rd%'] = df['Def 3rd'] / total_def

    df['Carries per Touch'] = df['Carries'] / df['Touches']
    df['Rec per Touch'] = df['Rec'] / df['Touches']
    df['Att Pen/90'] = df['Att Pen'] / df['90s']
    df['CPA per Box Touch'] = df['CPA'] / df['Att Pen']
    df['Mis/90'] = df['Mis'] / df['90s']
    df['Dis Ratio'] = df['Dis'] / (df['Mis'] + df['Dis'])

    return df