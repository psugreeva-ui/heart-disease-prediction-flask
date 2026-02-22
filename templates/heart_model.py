import pandas as pd
import joblib
data = {
    "Age":[25,35,45,50,23,52,48,33],
    "BP":[120,130,140,150,110,160,155,125],
    "Disease":[0,0,1,1,0,1,1,0]
}
df = pd.DataFrame(data)
x = df[["Age","BP"]]
y = df["Disease"]
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(x,y)
joblib.dump(model, "../heart.pkl")
print("Model saved successfully")
