## 3. 2 подхода к борьбе с переобучением дерева

## Первый подход - pre-pruning

Когда мы до построения дерева задаем ограничения

- max_depth

- min_samples_leaf

- min_samples_split

- max_leaf_nodes

- min_impurity_decrease

Главный минус - мы заранее дерево ограничили и возможно оно недообучится,
если мы неоптимальные параметры подобрали.

### Второй подход - post-pruning

Мы строим дерево без ограничений - почти полностью.

А потом обученное дерево обрезаем - лишние узлы удаляются.

Для этого есть параметр `cpp_alpha` в sklearn

Чем больше `cpp_alpha`, тем сильнее обрезка.

При `cpp_alpha = 0` обрезки нет.

### Как выглядят post-pruning и pre-pruning в sklearn

```py
from sklearn.tree import DecisionTreeClassifier

clf = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    max_leaf_nodes=32,
    min_impurity_decrease=0.001,
    ccp_alpha=0.0,
    random_state=42
)
```

По умолчанию дерево в sklearn растёт почти без ограничений: max_depth=None, min_samples_leaf=1, max_leaf_nodes=None.

Поэтому по умолчанию дерево почти всегда переобучится.



