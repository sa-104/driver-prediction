import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import OneHotEncoder 
from sklearn.compose import ColumnTransformer 
from sklearn.pipeline import Pipeline 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import jpholiday
from sklearn.metrics import  mean_absolute_error,mean_squared_error

#ドライバー
df_driver = pd.read_csv('driver_data.csv',encoding='shift_jis')
df_driver['campaign_level'] = df_driver['campaign_level'].replace('', pd.NA)

#天気
df_weather = pd.read_csv('weather_data.csv', encoding='shift_jis')
df_weather = df_weather[['福岡', '久留米' , '八幡', '長崎', '熊本', '大分', '宮崎', '鹿児島']]
df_weather = df_weather.rename(columns={    
    '福岡': '福岡(天気)',
    '久留米': '久留米(天気)',
    '八幡': '八幡(天気)',
    '長崎': '長崎(天気)',
    '熊本': '熊本(天気)',
    '大分': '大分(天気)',
    '宮崎': '宮崎(天気)',
    '鹿児島': '鹿児島(天気)'
    })
df_weather['date'] = df_driver['date']
df_weather['久留米(天気)'] = df_weather['久留米(天気)'].fillna(df_weather['福岡(天気)'])
df_weather['八幡(天気)'] = df_weather['八幡(天気)'].fillna(df_weather['福岡(天気)'])



#天気詳細
df_weather_detail = pd.read_csv('weather_detail.csv', encoding='shift_jis')
df_weather_detail = df_weather_detail[[
    '福岡','福岡.3','福岡.7','久留米','久留米.3','久留米.6','八幡','八幡.3','八幡.6',
    '長崎','長崎.3','長崎.7','熊本','熊本.3','熊本.7','大分','大分.3','大分.7',
    '宮崎','宮崎.3','宮崎.7','鹿児島','鹿児島.3','鹿児島.7']]

df_weather_detail = df_weather_detail.drop(1)
df_weather_detail = df_weather_detail.drop(0)
df_weather_detail = df_weather_detail.reset_index(drop=True)
df_weather_detail = df_weather_detail.rename(columns={
    '福岡': '福岡(平均気温℃)',
    '福岡.3': '福岡(降水量合計mm)',
    '福岡.7': '福岡(降雪量合計mm)',
    '久留米': '久留米(平均気温℃)',
    '久留米.3': '久留米(降水量合計mm)',
    '久留米.6': '久留米(降雪量合計mm)',
    '八幡': '八幡(平均気温℃)',
    '八幡.3': '八幡(降水量合計mm)',
    '八幡.6': '八幡(降雪量合計mm)',
    '長崎': '長崎(平均気温℃)',
    '長崎.3': '長崎(降水量合計mm)',
    '長崎.7': '長崎(降雪量合計mm)',
    '熊本': '熊本(平均気温℃)',
    '熊本.3': '熊本(降水量合計mm)',
    '熊本.7': '熊本(降雪量合計mm)',
    '大分': '大分(平均気温℃)',
    '大分.3': '大分(降水量合計mm)',
    '大分.7': '大分(降雪量合計mm)',
    '宮崎': '宮崎(平均気温℃)',
    '宮崎.3': '宮崎(降水量合計mm)',
    '宮崎.7': '宮崎(降雪量合計mm)',
    '鹿児島': '鹿児島(平均気温℃)',
    '鹿児島.3': '鹿児島(降水量合計mm)',
    '鹿児島.7': '鹿児島(降雪量合計mm)'
})
df_weather_detail['久留米(降雪量合計mm)'] = df_weather_detail['久留米(降雪量合計mm)'].fillna(df_weather_detail['福岡(降雪量合計mm)'])
df_weather_detail['八幡(降雪量合計mm)'] = df_weather_detail['八幡(降雪量合計mm)'].fillna(df_weather_detail['福岡(降雪量合計mm)'])
df_weather_detail = df_weather_detail.apply(pd.to_numeric, errors='coerce') #数値化
df_weather_detail['date'] = df_driver['date']

all_data = df_driver.merge(df_weather)
all_data = all_data.merge(df_weather_detail)

all_data['campaign_level'] = all_data['campaign_level'].fillna('NoCampain')

all_data['date'] = pd.to_datetime(all_data['date'])
all_data['day'] = pd.to_datetime(all_data['date'])
all_data.loc[all_data['campaign_level'] == 'high','campaign_level'] = 4
all_data.loc[all_data['campaign_level'] == 'middle','campaign_level'] = 3
all_data.loc[all_data['campaign_level'] == 'low','campaign_level'] = 2
all_data.loc[all_data['campaign_level'] == 'NoCampain','campaign_level'] = 1
all_data['campaign_level'] = all_data['campaign_level'].astype('int')
all_data['is_weekend'] = all_data['day'].dt.weekday.isin([5, 6]).astype(int)
all_data['is_holiday'] = all_data['day'].apply(
    lambda x: 1 if jpholiday.is_holiday(x) else 0
)

all_data['diff_1d'] = all_data['Y'] - all_data['Y'].shift(1)
all_data['diff_7d'] = all_data['Y'] - all_data['Y'].shift(7)
all_data = all_data.dropna(subset=['diff_1d', 'diff_7d'])



X = all_data[['campaign', 'campaign_level', '福岡(天気)', '久留米(天気)', '八幡(天気)',
               '福岡(平均気温℃)', '福岡(降水量合計mm)', '福岡(降雪量合計mm)', '久留米(平均気温℃)', '久留米(降水量合計mm)', '久留米(降雪量合計mm)', '八幡(平均気温℃)', 
               '八幡(降水量合計mm)', '八幡(降雪量合計mm)','is_weekend','is_holiday','diff_1d','diff_7d']].copy()

y = all_data[['Y']]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


categorical_features = ['福岡(天気)', '久留米(天気)','八幡(天気)']
numeric_features = ['campaign', 'campaign_level', 
               '福岡(平均気温℃)', '福岡(降水量合計mm)', '福岡(降雪量合計mm)', '久留米(平均気温℃)', '久留米(降水量合計mm)', '久留米(降雪量合計mm)', '八幡(平均気温℃)', 
               '八幡(降水量合計mm)', '八幡(降雪量合計mm)','is_weekend','is_holiday','diff_1d','diff_7d']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'  
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Ridge(alpha=1.0))
])


model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print('MAE:', mae)
print('RMSE:', rmse)
print('R2:', r2)



X_future = pd.DataFrame({
    '福岡(天気)': ['晴','晴','晴','雨','雨'],
    '久留米(天気)': ['晴','晴','晴','雨','雨'],
    '八幡(天気)': ['晴','晴','晴','雨','雨'],
    'campaign': [0,0,0,0,0],
    'campaign_level':[1,1,1,1,1], 
    '福岡(平均気温℃)':[16,14,11,13,5], 
    '福岡(降水量合計mm)':[0,0,0,0,0], 
    '福岡(降雪量合計mm)':[0,0,0,0,0],

        '久留米(平均気温℃)':[15,14,12,13,5], 
    '久留米(降水量合計mm)':[0,0,0,0,0], 
    '久留米(降雪量合計mm)':[0,0,0,0,0],

        '八幡(平均気温℃)':[14,10,14,13,5], 
    '八幡(降水量合計mm)':[0,0,0,0,0], 
    '八幡(降雪量合計mm)':[0,0,0,0,0],
    'is_weekend':[1,1,0,0,0],
    'is_holiday':[0,0,0,1,1],
    'diff_1d': [0,0,0,0,0],
    'diff_7d': [0,0,0,0,0]

})

pred_f = model.predict(X_future)
pred_f = np.round(pred_f, 1)

# 将来予測用の日付（サンプルとして固定値を使用）
data_f = pd.to_datetime(['2025-12-21', '2025-12-22', '2025-12-23','2025-12-24','2025-12-25'])

df_pred_f = pd.DataFrame({
    'data': data_f,
    '稼働人数': pred_f

})
print('【 Y 稼働予測（2025/12/21～12/25)】')

print(df_pred_f)