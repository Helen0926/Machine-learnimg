#!/usr/bin/env python
# coding: utf-8

# In[28]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 讀取兩份檔案
df_watch = pd.read_csv('C:\有看短影音.csv',encoding='big5')
df_no_watch = pd.read_csv('C:\無看短影音.csv',encoding='big5')

# 加上標籤：1 表示有看，0 表示沒看
df_watch['label'] = 1
df_no_watch['label'] = 0

# 合併資料
df_all = pd.concat([df_watch, df_no_watch], ignore_index=True)

# 檢查欄位
print("資料欄位：", df_all.columns)

# 假設我們使用以下腦波頻段與特徵值作為特徵
features = ['Delta', 'Theta', 'Low_Alpha', 'High_Alpha', 
            'Low_Beta', 'High_Beta', 'Low_Gamma', 'Mid_Gamma', 
            'ATT', 'MED']

X = df_all[features]
y = df_all['label']

# 分割訓練與測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 建立模型
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 預測
y_pred = clf.predict(X_test)

# 評估結果
print("=== 混淆矩陣 ===")
print(confusion_matrix(y_test, y_pred))
print("\n=== 分類報告 ===")
print(classification_report(y_test, y_pred))


# In[29]:


print(df_all.columns.tolist())


# In[30]:


from sklearn.model_selection import cross_val_score
scores = cross_val_score(clf, X, y, cv=5)
print("平均正確率：", scores.mean())


# In[31]:


from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'SVM': SVC(),
    'KNN': KNeighborsClassifier(),
    'GradientBoosting': GradientBoostingClassifier()
}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    print(f'{name} 平均正確率: {scores.mean():.3f}')


# In[12]:


import matplotlib.pyplot as plt
import seaborn as sns

importances = clf.feature_importances_
feature_names = X.columns
sns.barplot(x=importances, y=feature_names)
plt.title('特徵重要性')
plt.show()


# In[32]:


from sklearn.preprocessing import LabelEncoder

# 確保 Gender 已轉數字
le = LabelEncoder()
df_all['Gender'] = le.fit_transform(df_all['Gender'])

features = ['Delta', 'Theta', 'Low_Alpha', 'High_Alpha', 
            'Low_Beta', 'High_Beta', 'Low_Gamma', 'Mid_Gamma', 
            'ATT', 'MED', 'Age', 'Gender',
            'Quick_Reaction_Score', 'Quick_Selection_Score']

X = df_all[features]
y = df_all['label']

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(X_scaled[:5])


# In[33]:


from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

models = {
    'RandomForest': RandomForestClassifier(random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42)
}

for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y, cv=5)
    print(f'{name} 平均正確率: {scores.mean():.3f}')


# In[34]:


from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# 1. 切分訓練與測試集 (80%訓練，20%測試)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 2. 選擇模型，這裡用 SVM (你也可以用 RandomForest 或 LogisticRegression)
model = SVC(probability=True, random_state=42)
model.fit(X_train, y_train)

# 3. 預測測試集
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

# 4. 輸出評估結果
print("=== 混淆矩陣 ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== 分類報告 ===")
print(classification_report(y_test, y_pred))

# 5. 繪製 ROC 曲線
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
plt.plot(fpr, tpr, label=f'SVM ROC curve (AUC = {roc_auc_score(y_test, y_proba):.2f})')
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()


# In[35]:


from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

# 參數範圍
param_grid = {
    'C': [0.1, 1, 10, 100],           # 懲罰參數
    'kernel': ['linear', 'rbf'],      # 核心函數
    'gamma': ['scale', 'auto']        # kernel係數
}

svm = SVC(probability=True, random_state=42)
grid_search = GridSearchCV(svm, param_grid, cv=5, n_jobs=-1, scoring='accuracy')
grid_search.fit(X_scaled, y)

print("最佳參數組合：", grid_search.best_params_)
print("最佳交叉驗證正確率：", grid_search.best_score_)


# In[25]:


get_ipython().system('pip install shap')


# In[44]:


import shap

explainer = shap.TreeExplainer(rf, feature_perturbation="interventional")

# 使用 explainer 對資料做解釋，這會回傳 Explanation 物件
shap_values = explainer(X_scaled)

print("X_scaled shape:", X_scaled.shape)
print("shap_values.values shape:", shap_values.values.shape)

# shap_values.values 的 shape 應該是 (樣本數, 特徵數) 或 (樣本數, 特徵數, 類別數)

# 畫 summary plot
shap.summary_plot(shap_values.values, X_scaled, feature_names=features)


# In[45]:


shap.summary_plot(shap_values.values[:, :, 1], X_scaled, feature_names=features)


# In[46]:


shap.summary_plot(shap_values.values[:, :, 0], X_scaled, feature_names=features)


# In[47]:


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# y_test: 實際標籤, y_pred: 預測結果（請用你的變數名）
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[0, 1], yticklabels=[0, 1])
plt.xlabel('預測標籤')
plt.ylabel('實際標籤')
plt.title('混淆矩陣（Confusion Matrix）')
plt.show()


# In[ ]:




