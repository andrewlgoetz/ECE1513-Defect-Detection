from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def train_svm(X_train, y_train):
    # Scale the features before training the SVM
    #max_iter=5000
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, max_iter=1000, random_state=42, dual=False)
    )

    model.fit(X_train, y_train)
    return model


def apply_pca(X_train, X_val, X_test, n_components=50):
    # Fit PCA using training data only to avoid data leakage
    pca = PCA(n_components=n_components, random_state=42)

    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    X_test_pca = pca.transform(X_test)

    return X_train_pca, X_val_pca, X_test_pca, pca

## explore alternatives otuside of course concepts later, UMAP, etc.


def evaluate_model(model, X, y):
    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    macro_f1 = f1_score(y, predictions, average="macro")

    print(f"Accuracy: {accuracy:.3f}")
    print(f"Macro-F1: {macro_f1:.3f}")
    print("Confusion matrix:")
    print(confusion_matrix(y, predictions, labels=range(8)))

    return accuracy, macro_f1
