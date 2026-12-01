import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer


```python
sns.set_style("whitegrid")
```


```python
df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive.zip")
```


```python
df.head(3)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>url</th>
      <th>address</th>
      <th>name</th>
      <th>online_order</th>
      <th>book_table</th>
      <th>rate</th>
      <th>votes</th>
      <th>phone</th>
      <th>location</th>
      <th>rest_type</th>
      <th>dish_liked</th>
      <th>cuisines</th>
      <th>approx_cost(for two people)</th>
      <th>reviews_list</th>
      <th>menu_item</th>
      <th>listed_in(type)</th>
      <th>listed_in(city)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>https://www.zomato.com/bangalore/jalsa-banasha...</td>
      <td>942, 21st Main Road, 2nd Stage, Banashankari, ...</td>
      <td>Jalsa</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>4.1/5</td>
      <td>775</td>
      <td>080 42297555\r\n+91 9743772233</td>
      <td>Banashankari</td>
      <td>Casual Dining</td>
      <td>Pasta, Lunch Buffet, Masala Papad, Paneer Laja...</td>
      <td>North Indian, Mughlai, Chinese</td>
      <td>800</td>
      <td>[('Rated 4.0', 'RATED\n  A beautiful place to ...</td>
      <td>[]</td>
      <td>Buffet</td>
      <td>Banashankari</td>
    </tr>
    <tr>
      <th>1</th>
      <td>https://www.zomato.com/bangalore/spice-elephan...</td>
      <td>2nd Floor, 80 Feet Road, Near Big Bazaar, 6th ...</td>
      <td>Spice Elephant</td>
      <td>Yes</td>
      <td>No</td>
      <td>4.1/5</td>
      <td>787</td>
      <td>080 41714161</td>
      <td>Banashankari</td>
      <td>Casual Dining</td>
      <td>Momos, Lunch Buffet, Chocolate Nirvana, Thai G...</td>
      <td>Chinese, North Indian, Thai</td>
      <td>800</td>
      <td>[('Rated 4.0', 'RATED\n  Had been here for din...</td>
      <td>[]</td>
      <td>Buffet</td>
      <td>Banashankari</td>
    </tr>
    <tr>
      <th>2</th>
      <td>https://www.zomato.com/SanchurroBangalore?cont...</td>
      <td>1112, Next to KIMS Medical College, 17th Cross...</td>
      <td>San Churro Cafe</td>
      <td>Yes</td>
      <td>No</td>
      <td>3.8/5</td>
      <td>918</td>
      <td>+91 9663487993</td>
      <td>Banashankari</td>
      <td>Cafe, Casual Dining</td>
      <td>Churros, Cannelloni, Minestrone Soup, Hot Choc...</td>
      <td>Cafe, Mexican, Italian</td>
      <td>800</td>
      <td>[('Rated 3.0', "RATED\n  Ambience is not that ...</td>
      <td>[]</td>
      <td>Buffet</td>
      <td>Banashankari</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.shape
```




    (51717, 17)




```python
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 51717 entries, 0 to 51716
    Data columns (total 17 columns):
     #   Column                       Non-Null Count  Dtype 
    ---  ------                       --------------  ----- 
     0   url                          51717 non-null  object
     1   address                      51717 non-null  object
     2   name                         51717 non-null  object
     3   online_order                 51717 non-null  object
     4   book_table                   51717 non-null  object
     5   rate                         43942 non-null  object
     6   votes                        51717 non-null  int64 
     7   phone                        50509 non-null  object
     8   location                     51696 non-null  object
     9   rest_type                    51490 non-null  object
     10  dish_liked                   23639 non-null  object
     11  cuisines                     51672 non-null  object
     12  approx_cost(for two people)  51371 non-null  object
     13  reviews_list                 51717 non-null  object
     14  menu_item                    51717 non-null  object
     15  listed_in(type)              51717 non-null  object
     16  listed_in(city)              51717 non-null  object
    dtypes: int64(1), object(16)
    memory usage: 6.7+ MB
    


```python
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>votes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>51717.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>283.697527</td>
    </tr>
    <tr>
      <th>std</th>
      <td>803.838853</td>
    </tr>
    <tr>
      <th>min</th>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>7.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>41.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>198.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>16832.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python

```


```python

```


```python
plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="rate",y="votes")
plt.show()
```


    
![png](output_9_0.png)
    



```python
df.drop_duplicates(inplace=True)

df['rate'] = df['rate'].astype(str).str.replace('/5', '', regex=False)

df['rate'] = pd.to_numeric(df['rate'], errors='coerce')

df['approx_cost(for two people)'] = (
    df['approx_cost(for two people)']
    .astype(str)
    .str.replace(',', '', regex=False)
)

df['approx_cost(for two people)'] = pd.to_numeric(
    df['approx_cost(for two people)'], errors='coerce'
)

df.dropna(subset=['rate'], inplace=True)

print(df.isnull().sum())
```

    url                                0
    address                            0
    name                               0
    online_order                       0
    book_table                         0
    rate                               0
    votes                              0
    phone                            814
    location                           0
    rest_type                        149
    dish_liked                     18203
    cuisines                          11
    approx_cost(for two people)      247
    reviews_list                       0
    menu_item                          0
    listed_in(type)                    0
    listed_in(city)                    0
    dtype: int64
    


```python
plt.figure(figsize=(10,5))
df['location'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 Restaurant Locations")
plt.xlabel("Location")
plt.ylabel("Number of Restaurants")
plt.show()
```


    
![png](output_11_0.png)
    



```python
plt.figure(figsize=(8,5))
sns.histplot(df['rate'], bins=20, kde=True)
plt.title("Restaurant Rating Distribution")
plt.show()
```


    
![png](output_12_0.png)
    



```python
sns.countplot(data=df, x='online_order')
plt.title("Online Order Availability")
plt.show()
```


    
![png](output_13_0.png)
    



```python

features = [
    'online_order',
    'book_table',
    'votes',
    'location',
    'rest_type',
    'cuisines',
    'approx_cost(for two people)'
]

X = df[features]
y = df['rate']

# Remove rows where target value is missing
valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

# Separate categorical and numerical columns
categorical = X.select_dtypes(include='object').columns
numerical = X.select_dtypes(exclude='object').columns

# Preprocessing
preprocessor = ColumnTransformer([
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical),

    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ]), numerical)
])

# Create model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

```

    Mean Absolute Error: 0.04534431819358341
    R2 Score: 0.9344922944100628
    


```python
plt.figure(figsize=(8,5))

plt.scatter(y_test, predictions)

plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")

plt.title("Actual vs Predicted Restaurant Ratings")

plt.show()
```


    
![png](output_15_0.png)
    



```python
new_restaurant = pd.DataFrame([{
    'online_order': 'Yes',
    'book_table': 'Yes',
    'votes': 500,
    'location': 'BTM',
    'rest_type': 'Casual Dining',
    'cuisines': 'North Indian',
    'approx_cost(for two people)': 800
}])

result = model.predict(new_restaurant)

print("Predicted Restaurant Rating:", round(result[0], 2))
```

    Predicted Restaurant Rating: 3.99
    


```python

```
