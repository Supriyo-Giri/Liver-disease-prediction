import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc


def plot_distributions(df):
    plt.figure()
    df.hist(figsize=(12,10))
    plt.suptitle("Feature Distributions")
    plt.savefig("static/distributions.png")
    plt.show()
    plt.close()


def plot_correlation(df):
    plt.figure(figsize=(10,8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.savefig("static/correlation.png")
    plt.show()
    plt.close()


def plot_target(df):
    plt.figure()
    sns.countplot(x='Dataset', data=df)
    plt.title("Target Distribution")
    plt.savefig("static/target.png")
    plt.show()
    plt.close()


def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    import pandas as pd

    plt.figure()
    feat_imp = pd.Series(importances, index=feature_names)
    feat_imp.sort_values().plot(kind='barh', title="Feature Importance")
    plt.savefig("static/feature_importance.png")
    plt.show()
    plt.close()


def plot_confusion(y_test, y_pred):
    plt.figure()
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("static/confusion.png")
    plt.show()
    plt.close()


def plot_roc(y_test, y_prob):
    plt.figure()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"AUC = {auc(fpr,tpr):.2f}")
    plt.plot([0,1],[0,1],'--')
    plt.legend()
    plt.title("ROC Curve")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.savefig("static/roc.png")
    plt.show()
    plt.close()