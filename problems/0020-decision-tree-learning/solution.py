import math
import numpy as np
from collections import Counter

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    # Your code here
    total=len(labels)

    if not total:
        return 0
    
    _, cnt= np.unique(labels, return_counts=True)
    probs= cnt/total
    log_probs= np.log2(probs)
    return np.sum(-probs*log_probs)

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    # Your code here
    parent_label= [ e[target_attr] for e in examples]
    parent_ent= calculate_entropy(parent_label)

    values= set([e[attr] for e in examples])
    ent=0

    for value in values:
        filtered_rows= [e for e in examples if e[attr]==value]
        filtered_labels= [row[target_attr] for row in filtered_rows]

        ent+= (len(filtered_rows)/len(examples)) * calculate_entropy(filtered_labels)
    
    return parent_ent - ent
    

def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    # Your code here

    counts = Counter(
        e[target_attr]
        for e in examples
    )

    max_count = max(counts.values())

    candidates = [
        cls
        for cls, cnt in counts.items()
        if cnt == max_count
    ]

    return sorted(candidates)[0]

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    # Your code here

    labels = [e[target_attr] for e in examples]

    # Base Case 1
    if len(set(labels)) == 1:
        return labels[0]

    # Base Case 2
    if not attributes:
        return majority_class(examples, target_attr)

    # Choose best attribute
    best_attr = None
    best_gain = -1

    for attr in attributes:
        gain = calculate_information_gain(
            examples,
            attr,
            target_attr
        )

        if gain > best_gain:
            best_gain = gain
            best_attr = attr

    tree = {best_attr: {}}

    remaining_attrs = [
        a for a in attributes
        if a != best_attr
    ]

    values = sorted(
        {e[best_attr] for e in examples}
    )

    for value in values:

        subset = [
            e for e in examples
            if e[best_attr] == value
        ]

        if not subset:
            tree[best_attr][value] = \
                majority_class(examples, target_attr)

        else:
            tree[best_attr][value] = \
                learn_decision_tree(
                    subset,
                    remaining_attrs,
                    target_attr
                )

    return tree