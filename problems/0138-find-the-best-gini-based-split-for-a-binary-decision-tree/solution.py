import numpy as np
from typing import Tuple

def gini(y):
    total= len(y)

    if not total:
        return 0
    
    var, cnts= np.unique(y, return_counts=True)

    return 1- np.sum((cnts/total)**2)


def find_best_split(X: np.ndarray, y: np.ndarray) -> Tuple[int, float]:
    """Return the (feature_index, threshold) that minimises weighted Gini impurity."""
    # ✏️ TODO: implement
    
    rows,feats = X.shape
    best_feat=None
    best_split=None
    best_impurity= float("inf")

    for feat_idx in range(feats):
        splits= np.unique(X[:,feat_idx])

        for thresold in splits:
            left_mask= X[:, feat_idx] <= thresold
            right_mask= ~left_mask

            left_child= y[left_mask]
            right_child= y[right_mask]

            left_cnt= left_child.shape[0]
            right_cnt= right_child.shape[0]

            left_gini= gini(left_child)
            right_gini= gini(right_child)

            weighted_score= (left_cnt/rows)*left_gini + (right_cnt/rows) * right_gini

            if weighted_score < best_impurity:
                best_impurity= weighted_score
                best_feat= feat_idx
                best_split= thresold
    
    return best_feat, best_split
