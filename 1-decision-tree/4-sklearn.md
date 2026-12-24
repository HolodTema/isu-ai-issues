## 4. DecisionTree в sklearn

### DecisionTreeClassifier пример

```py
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# признаки: возраст, доход (тыс.), была ли просрочка (0/1)
X = np.array([
    [17, 30, 0],
    [18, 60, 0],
    [25, 80, 1],
    [30, 120, 0],
    [22, 40, 0],
    [35, 90, 1],
    [19, 55, 0],
    [40, 150, 0],
    [28, 70, 1],
    [21, 45, 1],
])

# целевая переменная: 0 — отказ, 1 — выдача
y = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 0])

feature_names = ["age", "income", "overdue"]

clf = DecisionTreeClassifier(
    criterion="gini",
    max_depth=2,
    min_samples_leaf=2,
    random_state=42
)

clf.fit(X, y)

print("Предсказание:", clf.predict([[20, 50, 0]]))
print("Мягкая классификация (вероятности):", clf.predict_proba([[20, 50, 0]]))

# score всегда возвращает именно accuracy
print("Accuracy на train:", clf.score(X, y))
```

### DecisionTreeRegressor пример

```py
from sklearn.tree import DecisionTreeRegressor

Xr = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
yr = np.array([2, 3, 5, 5, 4, 5, 5, 3])

reg = DecisionTreeRegressor(
    criterion="squared_error",
    max_depth=2,
    min_samples_leaf=2,
    random_state=42
)

reg.fit(Xr, yr)

print("Прогноз:", reg.predict([[4.5]]))
print("R2 на train:", reg.score(Xr, yr))
```

### Внутреннее состояние дерева в поле tree_

```py
# индекс признака, по которому идет разбиение
print(clf.tree_.feature)

# порог разбиения
print(clf.tree_.threshold)

# индексы дочерних узлов
print(clf.tree_.children_left)
print(clf.tree_.children_right)

# класс-мода для классификатора
# или среднее для регрессора
print(clf.tree_.value)

# значение критерия в узле
print(clf.tree_.impurity)

# число объектов в узле
print(clf.tree_.n_node_samples)
```

### текстовая визуализация дерева

```py
from sklearn.tree import export_text

print(export_text(clf, feature_names=feature_names))
```

### Графическая визуализация дерева

```py
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(10, 6))
plot_tree(
    clf,
    feature_names=feature_names,
    class_names=["отказ", "выдача"],
    filled=True,
    rounded=True
)
plt.show()
```

### Поле feature_importances_

это не реальная важность, а важность относительно наименьшего impurity

```py
importances = clf.feature_importances_

for name, imp in zip(feature_names, importances):
    print(f"{name}: {imp:.3f}")
```