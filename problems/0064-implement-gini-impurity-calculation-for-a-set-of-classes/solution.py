
import numpy as np

def gini_impurity(y):
    """
    Calculate Gini Impurity for a list of class labels.

    :param y: List of class labels
    :return: Gini Impurity rounded to three decimal places
    """

    y= np.array(y)
    total= len(y)

    vars, counts= np.unique(y, return_counts=True)    
    probs= counts/total
    purity= np.sum(probs**2)
    val= 1-purity

    return round(val,3)