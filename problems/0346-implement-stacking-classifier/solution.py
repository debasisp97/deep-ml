import numpy as np

def stacking_classifier(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                        base_classifiers: list, meta_classifier, n_folds: int = 5) -> np.ndarray:
    """
    Implement a stacking classifier ensemble.
    
    Args:
        X_train: Training features of shape (n_samples, n_features)
        y_train: Training labels of shape (n_samples,)
        X_test: Test features of shape (m_samples, n_features)
        base_classifiers: List of classifier functions
        meta_classifier: Meta-level classifier function
        n_folds: Number of cross-validation folds
    
    Returns:
        np.ndarray: Final predictions on X_test
    """
    # Your code here
    
    n_samples= X_train.shape[0]
    n_test= X_test.shape[0]
    n_base= len(base_classifiers)

    meta_train= np.zeros((n_samples, n_base))
    meta_test= np.zeros((n_test, n_base))

    fold_size= n_samples // n_folds

    for j, clf in enumerate(base_classifiers):
        for fold in range(n_folds):
            start = fold * fold_size

            if fold == n_folds-1 :
                end= n_samples
            else:
                end= start+fold_size

            val_idx= np.arange(start,end)

            train_idx= np.concatenate([np.arange(0,start), np.arange(end, n_samples)])

            X_fit= X_train[train_idx]
            y_fit= y_train[train_idx]
            X_val= X_train[val_idx]

            preds= clf(X_fit,y_fit,X_val)
            
            meta_train[val_idx, j] = preds

            meta_test[:,j] = clf(X_train,y_train, X_test)

    final_preds= meta_classifier(meta_train,y_train, meta_test)

    return np.asarray(final_preds, dtype=int)













