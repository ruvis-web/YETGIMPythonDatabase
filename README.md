# YETGIMPythonDatabase
YETGIMPythonDatabase
Abonelik Tabanlı Dijital Platformlarda Müşteri Kaybı (Churn) Analizi ve Tahmini
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

import warnings
warnings.filterwarnings("ignore")

plt.style.use("seaborn-v0_8")
np.random.seed(42)

n_customers = 2000

customers = pd.DataFrame({
    "customer_id": range(1, n_customers + 1),
    "age": np.random.randint(18, 70, n_customers),
    "gender": np.random.choice(["M", "F"], n_customers),
    "country": np.random.choice(["TR", "DE", "UK", "FR"], n_customers),
})

subscriptions = pd.DataFrame({
    "customer_id": range(1, n_customers + 1),
    "plan_type": np.random.choice(["Basic", "Standard", "Premium"], n_customers),
    "monthly_fee": np.random.choice([49, 79, 129], n_customers),
    "tenure_months": np.random.randint(1, 48, n_customers),
    "auto_renew": np.random.choice([0, 1], n_customers)
})

usage_logs = pd.DataFrame({
    "customer_id": range(1, n_customers + 1),
    "avg_weekly_hours": np.random.gamma(2, 5, n_customers),
    "login_frequency": np.random.randint(1, 30, n_customers),
    "device_count": np.random.randint(1, 5, n_customers)
})

payments = pd.DataFrame({
    "customer_id": range(1, n_customers + 1),
    "late_payments": np.random.randint(0, 5, n_customers),
    "refund_requests": np.random.binomial(1, 0.1, n_customers)
})
df = customers \
    .merge(subscriptions, on="customer_id") \
    .merge(usage_logs, on="customer_id") \
    .merge(payments, on="customer_id")

# Kategorik encode
df["gender"] = df["gender"].map({"M": 1, "F": 0})
df["plan_type"] = LabelEncoder().fit_transform(df["plan_type"])
df["country"] = LabelEncoder().fit_transform(df["country"])
# Churn tanımı:
# - Düşük kullanım
# - Kısa tenure
# - Geç ödeme geçmişi

df["churn"] = (
    (df["avg_weekly_hours"] < 3) &
    (df["tenure_months"] < 6) &
    (df["late_payments"] > 1)
).astype(int)

df["churn"].value_counts(normalize=True)
sns.boxplot(x="churn", y="avg_weekly_hours", data=df)
plt.title("Churn vs Kullanım Süresi")
plt.show()

sns.barplot(x="churn", y="late_payments", data=df)
plt.title("Churn vs Geç Ödemeler")
plt.show()
seg_features = [
    "tenure_months",
    "avg_weekly_hours",
    "login_frequency",
    "monthly_fee"
]

scaler = StandardScaler()
X_seg = scaler.fit_transform(df[seg_features])

kmeans = KMeans(n_clusters=4, random_state=42)
df["segment"] = kmeans.fit_predict(X_seg)

df.groupby("segment")[seg_features].mean()
features = [
    "age", "gender", "country",
    "plan_type", "monthly_fee",
    "tenure_months", "auto_renew",
    "avg_weekly_hours", "login_frequency",
    "late_payments", "refund_requests"
]

X = df[features]
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "Gradient Boosting": GradientBoostingClassifier()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n{name}")
    print(classification_report(y_test, y_pred))
rf = models["Random Forest"]

importance = pd.DataFrame({
    "Feature": features,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

sns.barplot(x="Importance", y="Feature", data=importance)
plt.title("Churn Feature Importance")
plt.show()
