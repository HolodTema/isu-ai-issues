## 4. boosting

boosting - самый эффективный ансамблевый метод.

В boosting тоже есть деревья первого слоя и выходное дерево (второй слой).

Только в отличие от stacking, мы передаем в выходное дерево не только 
результаты прогнозов деревьев первого слоя, но еще и сами входные данные.

То есть выходное дерево знает сами входные данные и прогнозы, которые первый слой наделал на этих входных данных. Выходное дерево обучается и на том и на этом одновременно.

boosting медленнее по времени и памяти чем bagging или stacking.

boosting качественнее, чем bagging или stacking.

![alt text](image-2.png)

### AdaBoost на sklearn

В adaboost в отличие от обычного boosting есть множество связок первый-второй слой, которые идут друг за другом.

Число пар вида `деревья первого слоя + выходное дерево` задается параметром `n_estimators`

```py
from sklearn.ensemble import AdaBoostClassifier
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

clf = AdaBoostClassifier(
    DecisionTreeClassifier(max_depth=1),
     n_estimators=100,
      random_state=0
)

clf.fit(X, y)
clf.predict([[0, 0, 0, 0]])
clf.score(X, y)
```