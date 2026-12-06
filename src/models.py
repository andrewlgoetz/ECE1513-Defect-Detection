from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def train_svm(X_train, y_train):
    # Hinge loss gives a linear SVM, trained efficiently using SGD.
    model = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="hinge",
            alpha=0.0001,
            max_iter=200,
            tol=0.001,
            n_iter_no_change=5,
            random_state=42,
        ),
    )

    model.fit(X_train, y_train)
    return model


def train_kernel_svm(X_train, y_train, C=10, gamma="scale", class_weight=None):
    # RBF-kernel SVM: nonlinear decision boundary.
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=C, gamma=gamma, class_weight=class_weight),
    )
    model.fit(X_train, y_train)
    return model


def apply_pca(X_train, X_val, X_test, n_components=50):
    # Fit PCA using training data only to avoid data leakage
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)

    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    X_test_pca = pca.transform(X_test)

    return X_train_pca, X_val_pca, X_test_pca, pca


def apply_umap(X_train, X_val=None, X_test=None, n_components=50):
    # Import here so the PCA experiments can run without umap-learn.
    from umap import UMAP

    # Fit the neighborhood structure using only the training features.
    reducer = UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.1,
        n_epochs=100,
        random_state=42,
        n_jobs=1,
        verbose=True,
    )
    X_train_umap = reducer.fit_transform(X_train)
    X_val_umap = reducer.transform(X_val) if X_val is not None else None
    X_test_umap = reducer.transform(X_test) if X_test is not None else None

    return X_train_umap, X_val_umap, X_test_umap, reducer


def evaluate_model(model, X, y):
    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    macro_f1 = f1_score(y, predictions, average="macro")

    print(f"Accuracy: {accuracy:.3f}")
    print(f"Macro-F1: {macro_f1:.3f}")
    print("Confusion matrix:")
    print(confusion_matrix(y, predictions, labels=range(8)))

    return accuracy, macro_f1
