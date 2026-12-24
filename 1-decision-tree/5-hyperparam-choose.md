## 5. Перебор гиперпараметров дерева

У DecisionTree есть гиперпараметры, которые мы задаем еще до начала обучения

- max_depth

- min_samples_leaf

- min_samples_split

- max_leaf_nodes

- min_impurity_decrease

- ccp_alpha

- criterion

### Эти гиперпараметры можно подобрать внутренним способом

Оптимальные гиперпараметры, чтобы дерево не переобучилось и не недообучилось.

Нельзя перебирать гиперпараметры на train выборке - дерево и так 
видит эти данные и так всегда на них будет лучше

Нельзя перебирать гиперпараметры на test выборке - она только 
для оценки качества обучения и метрик.

### Для регрессии юзают кроссвалидацию через StratifiedKFold

stratified значит что в каждом фолде баланс классов сохраняется

```py
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

### Для классификации юзают кроссвалидацию через KFold

```py
from sklearn.model_selection import KFold

cv = KFold(n_splits=5, shuffle=True, random_state=42)
```

### GridSearchCV - класс-утилита для внутреннего подбора гиперпараметра

мы создаем словарь param-grid, что мы будем перебирать. И по какой 
метрике выбираем лучший вариант

return_train_score - показывать ли значение метрике на train-выборке. Для контроля переобучения

```py
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, 6, 8, None],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_leaf_nodes": [None, 10, 20, 32],
}

grid = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1,
    return_train_score=True
)

grid.fit(X_train, y_train)

print("Лучшие параметры:", grid.best_params_)
print("Лучший CV-score:", grid.best_score_)

best_tree = grid.best_estimator_
print(classification_report(y_test, best_tree.predict(X_test)))
```

### Пример перебора cpp_alpha то есть обрезки дерева

```py
param_grid = {
    "ccp_alpha": np.logspace(-5, -1, 20)
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print(grid.best_params_)
print(grid.best_score_)
```
