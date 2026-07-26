
# Complete Streamlit app for Churn_Modelling.csv
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

st.set_page_config(page_title="ML Model Comparison",layout="wide")
st.title("Machine Learning Model Comparison")

uploaded_file=st.file_uploader("Upload Churn_Modelling.csv",type="csv")

if uploaded_file is not None:
    df=pd.read_csv(uploaded_file)

    st.subheader("Dataset")
    st.dataframe(df.head())

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    option=st.selectbox("Missing Value Handling",
                        ["Do Nothing","Drop Missing Values","Fill Mean/Mode"])

    if option=="Drop Missing Values":
        df=df.dropna()
    elif option=="Fill Mean/Mode":
        for c in df.columns:
            if df[c].dtype=="object":
                df[c]=df[c].fillna(df[c].mode()[0])
            else:
                df[c]=df[c].fillna(df[c].mean())

    target=st.selectbox("Target Column",df.columns,index=list(df.columns).index("Exited") if "Exited" in df.columns else 0)

    if st.button("Train Models"):
        X=df.drop(columns=[target])
        y=df[target]

        for c in ["RowNumber","CustomerId","Surname"]:
            if c in X.columns:
                X=X.drop(columns=c)

        for c in X.columns:
            if X[c].dtype=="object":
                le=LabelEncoder()
                X[c]=le.fit_transform(X[c].astype(str))

        X = pd.get_dummies(X, drop_first=True)


        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

        models={
            "Logistic Regression":LogisticRegression(max_iter=1000),
            "Decision Tree":DecisionTreeClassifier(random_state=42),
            "Random Forest":RandomForestClassifier(random_state=42),
            "XGBoost":XGBClassifier(eval_metric="logloss")
        }

        rows=[]
        trained={}
        for name,model in models.items():
            model.fit(X_train,y_train)
            trained[name]=model
            pred=model.predict(X_test)
            rows.append({
                "Model":name,
                "Accuracy":accuracy_score(y_test,pred),
                "Precision":precision_score(y_test,pred,average="weighted",zero_division=0),
                "Recall":recall_score(y_test,pred,average="weighted",zero_division=0),
                "F1 Score":f1_score(y_test,pred,average="weighted",zero_division=0)
            })

        results_df=pd.DataFrame(rows)
        leaderboard=results_df.sort_values("Accuracy",ascending=False)

        st.subheader("Leaderboard")
        st.dataframe(leaderboard)

        st.subheader("Performance")
        st.dataframe(results_df)

        st.download_button("Download CSV",results_df.to_csv(index=False).encode(),"results.csv","text/csv")

        fig,ax=plt.subplots(figsize=(8,4))
        sns.barplot(data=results_df,x="Model",y="Accuracy",ax=ax)
        plt.xticks(rotation=20)
        st.pyplot(fig)

        best=leaderboard.iloc[0]["Model"]
        st.success(f"Best Model: {best}")

        selected=st.selectbox("Confusion Matrix Model",list(trained.keys()))
        pred=trained[selected].predict(X_test)
        cm=confusion_matrix(y_test,pred)

        fig2,ax2=plt.subplots(figsize=(5,4))
        sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",ax=ax2)
        ax2.set_xlabel("Predicted")
        ax2.set_ylabel("Actual")
        st.pyplot(fig2)
else:
    st.info("Upload a CSV file.")
