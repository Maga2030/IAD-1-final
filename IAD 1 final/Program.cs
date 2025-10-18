using System;
using System.Net;
using System.Runtime.Intrinsics.X86;
using System.Text.RegularExpressions;
using static System.Runtime.InteropServices.JavaScript.JSType;

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
from scipy.stats import shapiro
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

sns.set()
os.makedirs("plots", exist_ok=True)

df = pd.read_csv("C:/Users/Professional/Downloads/insurance.csv")
print("Shape:", df.shape)
print(df.head(5))
print("\nDtypes:\n", df.dtypes)
print("\nMissing:\n", df.isna().sum())
print("\nDescribe:\n", df.describe(include='all').T)

num_cols = ['age','bmi','children','charges']
cat_cols = ['sex','smoker','region']

for c in num_cols:
    plt.figure()
    sns.boxplot(x=df[c])
    plt.title(c)
    plt.savefig(f"plots/box_{c}.png")
    plt.close()

def iqr_outliers(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5*iqr, q3 + 1.5*iqr
    return s[(s < low) | (s > high)]

for c in num_cols:
    print(f"{c} outliers:", len(iqr_outliers(df[c])))

for c in cat_cols:
    print(f"\n{c} value_counts:\n", df[c].value_counts())
    plt.figure()
    sns.countplot(x=df[c])
    plt.title(c)
    plt.savefig(f"plots/count_{c}.png")
    plt.close()

for c in ['age','bmi','charges']:
    plt.figure()
    sns.histplot(df[c], kde=True)
    plt.title(c)
    plt.savefig(f"plots/hist_{c}.png")
    plt.close()
    sm.qqplot(df[c], line='s')
    plt.title(f"qq_{c}")
    plt.savefig(f"plots/qq_{c}.png")
    plt.close()

corr = df.select_dtypes(include=[np.number]).corr()
plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, fmt=".2f")
plt.title("corr")
plt.savefig("plots/corr.png")
plt.close()
print("\nCorrelation matrix:\n", corr)

for c in cat_cols + ['children']:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[c] if c!='children' else df[c].astype(str), y=df['charges'])
    plt.title(f"charges by {c}")
    plt.savefig(f"plots/box_charges_{c}.png")
    plt.close()

print("\nSkew charges:", df['charges'].skew(), "Kurtosis:", df['charges'].kurtosis())
sample = df['charges'] if len(df) <= 500 else df['charges'].sample(500, random_state=1)
stat, p = shapiro(sample)
print("Shapiro charges: stat, p =", stat, p)

s = df[df['smoker']=='yes']['charges']
ns = df[df['smoker']=='no']['charges']
tstat, tp = stats.ttest_ind(s, ns, equal_var=False)
print("t-test smokers vs nonsmokers: t, p =", tstat, tp)

groups = [g['charges'].values for _, g in df.groupby('region')]
f, p_an = stats.f_oneway(*groups)
print("ANOVA region: F, p =", f, p_an)

X_vif = df[['age','bmi','children']].copy()
X_vif = sm.add_constant(X_vif)
vif = pd.DataFrame({'feature': X_vif.columns,
                    'VIF': [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]})
print("\nVIF:\n", vif)

df['log_charges'] = np.log1p(df['charges'])
df['age_bmi'] = df['age'] * df['bmi']

numerical = ['age','bmi','children','age_bmi']
categorical = ['sex','smoker','region']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical)
])

y = df['log_charges']
X = df[numerical + categorical]

pipeline = Pipeline([
    ('prep', preprocessor),
    ('lr', LinearRegression())
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
coef = pipeline.named_steps['lr'].coef_
num_names = numerical
cat_names = pipeline.named_steps['prep'].named_transformers_['cat'].get_feature_names_out(categorical)
feat_names = list(num_names) + list(cat_names)
coefs = pd.Series(coef, index=feat_names)
print("\nTop coefficients:\n", coefs.sort_values(ascending=False).head(10))

cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='r2')
print("\nCV R2 scores:", cv_scores, "mean:", cv_scores.mean())

y_pred_log = pipeline.predict(X_test)
y_test_orig = np.expm1(y_test)
y_pred_orig = np.expm1(y_pred_log)

print("\nMetrics (log-scale):")
print("R2:", r2_score(y_test, y_pred_log))
print("MSE:", mean_squared_error(y_test, y_pred_log))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_log)))
print("MAE:", mean_absolute_error(y_test, y_pred_log))

print("\nMetrics (original):")
print("R2:", r2_score(y_test_orig, y_pred_orig))
print("MSE:", mean_squared_error(y_test_orig, y_pred_orig))
print("RMSE:", np.sqrt(mean_squared_error(y_test_orig, y_pred_orig)))
print("MAE:", mean_absolute_error(y_test_orig, y_pred_orig))

resid = y_test - y_pred_log
plt.figure()
sns.histplot(resid, kde=True)
plt.title("residuals_log")
plt.savefig("plots/residuals_log_hist.png")
plt.close()
sm.qqplot(resid, line='s')
plt.savefig("plots/residuals_log_qq.png")
plt.close()
plt.figure()
plt.scatter(y_pred_log, resid, alpha=0.6)
plt.axhline(0, linestyle='--')
plt.xlabel("pred_log")
plt.ylabel("resid")
plt.savefig("plots/resid_vs_pred.png")
plt.close()

plt.figure()
plt.scatter(y_test_orig, y_pred_orig, alpha=0.6)
plt.plot([y_test_orig.min(), y_test_orig.max()], [y_test_orig.min(), y_test_orig.max()], 'r--')
plt.xlabel("real_charges")
plt.ylabel("pred_charges")
plt.title("pred vs real")
plt.savefig("plots/pred_vs_real.png")
plt.close()

coef_df = coefs.reset_index()
coef_df.columns = ['feature','coef']
coef_df['abs'] = coef_df['coef'].abs()
coef_df = coef_df.sort_values('abs', ascending=False)
plt.figure(figsize=(8,6))
sns.barplot(x='coef', y='feature', data=coef_df.head(15))
plt.title("features importance (coef)")
plt.savefig("plots/coef_importance.png")
plt.close()


ridge = Pipeline([('prep', preprocessor), ('ridge', Ridge(alpha=1.0))])
lasso = Pipeline([('prep', preprocessor), ('lasso', Lasso(alpha=0.001, max_iter=10000))])
ridge.fit(X_train, y_train)
lasso.fit(X_train, y_train)
print("\nRidge R2 test:", r2_score(y_test, ridge.predict(X_test)))
print("Lasso R2 test:", r2_score(y_test, lasso.predict(X_test)))

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
from scipy.stats import shapiro
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

sns.set()
os.makedirs("plots", exist_ok=True)

df = pd.read_csv("C:/Users/Professional/Downloads/insurance.csv")
print("Shape:", df.shape)
print(df.head(5))
print("\nDtypes:\n", df.dtypes)
print("\nMissing:\n", df.isna().sum())
print("\nDescribe:\n", df.describe(include='all').T)

num_cols = ['age','bmi','children','charges']
cat_cols = ['sex','smoker','region']

for c in num_cols:
    plt.figure()
    sns.boxplot(x=df[c])
    plt.title(c)
    plt.savefig(f"plots/box_{c}.png")
    plt.close()

def iqr_outliers(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5*iqr, q3 + 1.5*iqr
    return s[(s < low) | (s > high)]

for c in num_cols:
    print(f"{c} outliers:", len(iqr_outliers(df[c])))

for c in cat_cols:
    print(f"\n{c} value_counts:\n", df[c].value_counts())
    plt.figure()
    sns.countplot(x=df[c])
    plt.title(c)
    plt.savefig(f"plots/count_{c}.png")
    plt.close()

for c in ['age','bmi','charges']:
    plt.figure()
    sns.histplot(df[c], kde=True)
    plt.title(c)
    plt.savefig(f"plots/hist_{c}.png")
    plt.close()
    sm.qqplot(df[c], line='s')
    plt.title(f"qq_{c}")
    plt.savefig(f"plots/qq_{c}.png")
    plt.close()

corr = df.select_dtypes(include=[np.number]).corr()
plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, fmt=".2f")
plt.title("corr")
plt.savefig("plots/corr.png")
plt.close()
print("\nCorrelation matrix:\n", corr)

for c in cat_cols + ['children']:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[c] if c!='children' else df[c].astype(str), y=df['charges'])
    plt.title(f"charges by {c}")
    plt.savefig(f"plots/box_charges_{c}.png")
    plt.close()

print("\nSkew charges:", df['charges'].skew(), "Kurtosis:", df['charges'].kurtosis())
sample = df['charges'] if len(df) <= 500 else df['charges'].sample(500, random_state=1)
stat, p = shapiro(sample)
print("Shapiro charges: stat, p =", stat, p)

s = df[df['smoker']=='yes']['charges']
ns = df[df['smoker']=='no']['charges']
tstat, tp = stats.ttest_ind(s, ns, equal_var=False)
print("t-test smokers vs nonsmokers: t, p =", tstat, tp)

groups = [g['charges'].values for _, g in df.groupby('region')]
f, p_an = stats.f_oneway(*groups)
print("ANOVA region: F, p =", f, p_an)

X_vif = df[['age','bmi','children']].copy()
X_vif = sm.add_constant(X_vif)
vif = pd.DataFrame({'feature': X_vif.columns,
                    'VIF': [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]})
print("\nVIF:\n", vif)

df['log_charges'] = np.log1p(df['charges'])
df['age_bmi'] = df['age'] * df['bmi']

numerical = ['age','bmi','children','age_bmi']
categorical = ['sex','smoker','region']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical)
])

y = df['log_charges']
X = df[numerical + categorical]

pipeline = Pipeline([
    ('prep', preprocessor),
    ('lr', LinearRegression())
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
coef = pipeline.named_steps['lr'].coef_
num_names = numerical
cat_names = pipeline.named_steps['prep'].named_transformers_['cat'].get_feature_names_out(categorical)
feat_names = list(num_names) + list(cat_names)
coefs = pd.Series(coef, index=feat_names)
print("\nTop coefficients:\n", coefs.sort_values(ascending=False).head(10))

cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='r2')
print("\nCV R2 scores:", cv_scores, "mean:", cv_scores.mean())

y_pred_log = pipeline.predict(X_test)
y_test_orig = np.expm1(y_test)
y_pred_orig = np.expm1(y_pred_log)

print("\nMetrics (log-scale):")
print("R2:", r2_score(y_test, y_pred_log))
print("MSE:", mean_squared_error(y_test, y_pred_log))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_log)))
print("MAE:", mean_absolute_error(y_test, y_pred_log))

print("\nMetrics (original):")
print("R2:", r2_score(y_test_orig, y_pred_orig))
print("MSE:", mean_squared_error(y_test_orig, y_pred_orig))
print("RMSE:", np.sqrt(mean_squared_error(y_test_orig, y_pred_orig)))
print("MAE:", mean_absolute_error(y_test_orig, y_pred_orig))

resid = y_test - y_pred_log
plt.figure()
sns.histplot(resid, kde=True)
plt.title("residuals_log")
plt.savefig("plots/residuals_log_hist.png")
plt.close()
sm.qqplot(resid, line='s')
plt.savefig("plots/residuals_log_qq.png")
plt.close()
plt.figure()
plt.scatter(y_pred_log, resid, alpha=0.6)
plt.axhline(0, linestyle='--')
plt.xlabel("pred_log")
plt.ylabel("resid")
plt.savefig("plots/resid_vs_pred.png")
plt.close()

plt.figure()
plt.scatter(y_test_orig, y_pred_orig, alpha=0.6)
plt.plot([y_test_orig.min(), y_test_orig.max()], [y_test_orig.min(), y_test_orig.max()], 'r--')
plt.xlabel("real_charges")
plt.ylabel("pred_charges")
plt.title("pred vs real")
plt.savefig("plots/pred_vs_real.png")
plt.close()

coef_df = coefs.reset_index()
coef_df.columns = ['feature','coef']
coef_df['abs'] = coef_df['coef'].abs()
coef_df = coef_df.sort_values('abs', ascending=False)
plt.figure(figsize=(8,6))
sns.barplot(x='coef', y='feature', data=coef_df.head(15))
plt.title("features importance (coef)")
plt.savefig("plots/coef_importance.png")
plt.close()


ridge = Pipeline([('prep', preprocessor), ('ridge', Ridge(alpha=1.0))])
lasso = Pipeline([('prep', preprocessor), ('lasso', Lasso(alpha=0.001, max_iter=10000))])
ridge.fit(X_train, y_train)
lasso.fit(X_train, y_train)
print("\nRidge R2 test:", r2_score(y_test, ridge.predict(X_test)))
print("Lasso R2 test:", r2_score(y_test, lasso.predict(X_test)))

