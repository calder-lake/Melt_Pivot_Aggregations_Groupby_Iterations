#!/usr/bin/env python
# coding: utf-8

# In[111]:


import pandas as pd
import numpy as np


# In[101]:


#Load in data and view it
file_path = 'breast-cancer.data'

df = pd.read_csv(file_path, sep=',', header=None)
df = df.reset_index(names=['original_index'])
print(df)


# In[102]:


#Name columns according to documentation
df.columns = ['original_index','class', 'age', 'menopause', 'tumor-size', 'inv-nodes', 'node-caps', 'deg-malig', 'breast', 'breast-quad', 'irradiat']
df.head()


# In[103]:


#melt df with all but 3 columns as id_vars
df_melt = df.melt(id_vars= ['original_index', 'age', 'menopause', 'node-caps', 'inv-nodes', 'deg-malig', 'breast', 'breast-quad'], var_name="other")
len(df_melt)


# In[104]:


#View data and use pivot to 'unmelt' the data
df_melt.head()
df_unmelted= df_melt.pivot(index= ('original_index', 'age', 'menopause', 'node-caps', 'inv-nodes', 'deg-malig', 'breast', 'breast-quad'), columns='other')


# In[105]:


#Restructure the column names and order according to existing structure post-pivot
df_unmelted = df_unmelted['value'].reset_index()
df_unmelted.columns = ['original_index', 'age', 'menopause', 'node-caps', 'inv-nodes', 'deg-malig', 'breast', 'breast-quad', 'class', 'irradiat', 'tumor-size']
print(df_unmelted)


# In[98]:


#Use aggregation to calculate the mean degree of malignancy for the entire dataset
avg_deg_malig= df_unmelted['deg-malig'].agg('mean')
print(avg_deg_malig)


# In[99]:


#Use groupby to group by age group and calculate the mean degree of malignancy per group with aggregation
grouped = df_unmelted.groupby('age')
age_avg_deg_malig = grouped['deg-malig'].agg('mean')
print(age_avg_deg_malig)


# In[100]:


#Define a function to quantify categorical variables by age group
def categorical_value_counts(series):
    return series.value_counts().to_dict()

#Look at the numbers of tumor-size by age group
age_size_count = df_unmelted.groupby('age')['tumor-size'].agg(categorical_value_counts)

for key, value in age_size_count.items():
    print(f"{key}: {value}")

#Look at the numbers of irradiation by age group
age_irradiat_count = df_unmelted.groupby('age')['irradiat'].agg(categorical_value_counts)

for key, value in age_irradiat_count.items():
    print(f"{key}: {value}")

#Look at numbers of recurrency by age group
age_recurr_count = df_unmelted.groupby('age')['class'].agg(categorical_value_counts)

for key, value in age_recurr_count.items():
    print(f"{key}: {value}")


# In[110]:


#Use iterrows() to iterate over rows and print specified column values
for index, row in df_unmelted.iterrows():
    print(f"Index: {row['original_index']}, Menopause: {row['menopause']}, Age: {row['age']}, Tumor Size: {row['tumor-size']}")


# In[ ]:




