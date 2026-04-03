"""
ДОМАШНЄ ЗАВДАННЯ: Кластеризація даних
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.datasets import load_iris, make_blobs, make_moons
from sklearn.preprocessing import StandardScaler

plt.rcParams['font.family'] = 'DejaVu Sans'

# =====================================================================
# ЗАВДАННЯ 1: Власний синтетичний набір даних
# =====================================================================
print("="*60)
print("ЗАВДАННЯ 1: Створення власного набору даних")
print("="*60)

X_custom = np.array([
    # Спортсмени (фізична сила висока, магія низька)
    [95, 5], [90, 10], [92, 8], [88, 12], [85, 7],
    # Маги (фізична сила низька, магія висока)
    [10, 92], [8, 95], [12, 90], [5, 88], [15, 85],
    # Ремісники (середні показники)
    [50, 50], [45, 55], [55, 45], [48, 52], [52, 48],
    # Авантюристи (високі показники всього)
    [85, 85], [88, 82], [82, 88], [90, 80], [80, 90]
])

class_labels = (
    ['Sportsman']*5 + ['Mage']*5 + ['Craftsman']*5 + ['Adventurer']*5
)

kmeans_custom = KMeans(n_clusters=4, random_state=42, n_init=10)
labels_custom = kmeans_custom.fit_predict(X_custom)
centroids_custom = kmeans_custom.cluster_centers_

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

class_colors = {'Sportsman': '#e74c3c', 'Mage': '#3498db',
                'Craftsman': '#2ecc71', 'Adventurer': '#9b59b6'}
cluster_colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']

# Left: true classes
for i, (point, lbl) in enumerate(zip(X_custom, class_labels)):
    axes[0].scatter(point[0], point[1], color=class_colors[lbl],
                    s=120, edgecolors='black', alpha=0.85, linewidth=1)
patches = [mpatches.Patch(color=v, label=k) for k, v in class_colors.items()]
axes[0].legend(handles=patches, loc='upper left')
axes[0].set_title("Справжні класи персонажів", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Фізична сила")
axes[0].set_ylabel("Магічна енергія")
axes[0].grid(True, alpha=0.3)

# Right: K-Means result
for i, point in enumerate(X_custom):
    axes[1].scatter(point[0], point[1],
                    color=cluster_colors[labels_custom[i]],
                    s=120, edgecolors='black', alpha=0.85, linewidth=1)
axes[1].scatter(centroids_custom[:, 0], centroids_custom[:, 1],
                color='gold', marker='*', s=350, edgecolors='black',
                linewidth=1.5, zorder=5, label='Центроїди')
axes[1].legend(loc='upper left')
axes[1].set_title("Результат K-Means (4 кластери)", fontsize=13, fontweight='bold')
axes[1].set_xlabel("Фізична сила")
axes[1].set_ylabel("Магічна енергія")
axes[1].grid(True, alpha=0.3)

plt.suptitle("Завдання 1: Власний набір даних — Персонажі", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig("custom_dataset.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Завдання 1 виконано")

# =====================================================================
# ЗАВДАННЯ 2: Нелінійні дані (Make Moons)
# =====================================================================
print("\n" + "="*60)
print("ЗАВДАННЯ 2: Нелінійні дані (Make Moons)")
print("="*60)

X_moons, _ = make_moons(n_samples=300, noise=0.05, random_state=42)
scaler = StandardScaler()
X_moons_scaled = scaler.fit_transform(X_moons)

kmeans_moons = KMeans(n_clusters=2, random_state=42, n_init=10)
labels_kmeans_moons = kmeans_moons.fit_predict(X_moons_scaled)

dbscan_moons = DBSCAN(eps=0.3, min_samples=5)
labels_dbscan_moons = dbscan_moons.fit_predict(X_moons_scaled)

agglo_moons = AgglomerativeClustering(n_clusters=2)
labels_agglo_moons = agglo_moons.fit_predict(X_moons_scaled)

n_dbscan_clusters = len(set(labels_dbscan_moons)) - (1 if -1 in labels_dbscan_moons else 0)
n_noise = list(labels_dbscan_moons).count(-1)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

configs = [
    (None, "gray", "Оригінальні дані (Make Moons)", "Без кластеризації"),
    (labels_kmeans_moons, "viridis", "K-Means", "❌ Не підходить для форми 'місяців'"),
    (labels_dbscan_moons, "plasma", "DBSCAN (eps=0.3, min_samples=5)",
     f"✅ Відмінно! Кластерів: {n_dbscan_clusters}, шум: {n_noise}"),
    (labels_agglo_moons, "cool", "Agglomerative Clustering", "✅ Добре розпізнає форму"),
]

for ax, (labels, cmap, title, subtitle) in zip(axes.flat, configs):
    c = labels if labels is not None else 'steelblue'
    ax.scatter(X_moons[:, 0], X_moons[:, 1], c=c, cmap=cmap,
               edgecolor='k', s=30, linewidth=0.4, alpha=0.85)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10, fontweight='bold')
    ax.set_xlabel("Ознака 1")
    ax.set_ylabel("Ознака 2")
    ax.grid(True, alpha=0.2)

plt.suptitle("Завдання 2: Порівняння алгоритмів на нелінійних даних", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("moons_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Завдання 2 виконано")

# =====================================================================
# ЗАВДАННЯ 3: Дослідження параметрів DBSCAN
# =====================================================================
print("\n" + "="*60)
print("ЗАВДАННЯ 3: Параметри DBSCAN")
print("="*60)

iris = load_iris()
X_iris = iris.data[:, [2, 3]]
X_iris_scaled = StandardScaler().fit_transform(X_iris)

eps_values     = [0.2, 0.3, 0.5, 0.7]
min_samples_v  = [3,   5,  10,  15]

fig, axes = plt.subplots(4, 4, figsize=(18, 18))

for i, eps in enumerate(eps_values):
    for j, ms in enumerate(min_samples_v):
        dbscan = DBSCAN(eps=eps, min_samples=ms)
        labels = dbscan.fit_predict(X_iris_scaled)
        n_cl   = len(set(labels)) - (1 if -1 in labels else 0)
        n_noi  = list(labels).count(-1)

        sc = axes[i, j].scatter(X_iris_scaled[:, 0], X_iris_scaled[:, 1],
                                c=labels, cmap='tab10', edgecolor='k',
                                s=40, linewidth=0.4)
        axes[i, j].set_title(
            f"eps={eps}, min={ms}\nКл: {n_cl} | Шум: {n_noi}",
            fontsize=8.5, fontweight='bold')
        axes[i, j].tick_params(labelsize=7)
        if j == 0:
            axes[i, j].set_ylabel("Ширина пелюстки", fontsize=8)
        if i == 3:
            axes[i, j].set_xlabel("Довжина пелюстки", fontsize=8)

plt.suptitle("Завдання 3: Вплив параметрів DBSCAN (датасет Iris)",
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("dbscan_parameters.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Завдання 3 виконано")

# =====================================================================
# ЗАВДАННЯ 4: Передбачення для нових квітів
# =====================================================================
print("\n" + "="*60)
print("ЗАВДАННЯ 4: Передбачення для нових квітів")
print("="*60)

scaler_iris = StandardScaler()
X_iris_scaled2 = scaler_iris.fit_transform(X_iris)

kmeans_iris = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_iris.fit(X_iris_scaled2)

new_flowers = np.array([
    [1.5, 0.3],
    [3.0, 1.0],
    [5.0, 2.0],
    [2.0, 0.8],
    [4.0, 1.5]
])
new_flowers_scaled = scaler_iris.transform(new_flowers)
predictions = kmeans_iris.predict(new_flowers_scaled)

flower_names = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Left: scatter with predictions
sc = axes[0].scatter(X_iris_scaled2[:, 0], X_iris_scaled2[:, 1],
                     c=kmeans_iris.labels_, cmap='Set2',
                     edgecolor='k', s=50, alpha=0.6, label='Тренувальні дані')
axes[0].scatter(kmeans_iris.cluster_centers_[:, 0],
                kmeans_iris.cluster_centers_[:, 1],
                color='gold', marker='*', s=400, edgecolors='black',
                linewidth=1.5, zorder=6, label='Центроїди')

marker_colors = ['#e74c3c','#8e44ad','#1abc9c','#e67e22','#2980b9']
for i, (pt, pred) in enumerate(zip(new_flowers_scaled, predictions)):
    axes[0].scatter(pt[0], pt[1], color=marker_colors[i],
                    s=250, edgecolor='black', linewidth=2, marker='D', zorder=7)
    axes[0].annotate(f"Квітка {i+1}\nКл.{pred}",
                     (pt[0], pt[1]), xytext=(8, 8),
                     textcoords='offset points', fontsize=8.5,
                     bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

axes[0].set_title("Кластеризація Iris + нові квітки", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Довжина пелюстки (ст.)")
axes[0].set_ylabel("Ширина пелюстки (ст.)")
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# Right: result table
axes[1].axis('off')
table_data = [["Квітка", "Довж.", "Шир.", "Кластер", "Вид (ймовірний)"]]
for i, (f, pred) in enumerate(zip(new_flowers, predictions)):
    table_data.append([f"Квітка {i+1}", f"{f[0]}", f"{f[1]}",
                       str(pred), flower_names[pred]])

tbl = axes[1].table(cellText=table_data[1:], colLabels=table_data[0],
                    cellLoc='center', loc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1.5, 2.2)

for j in range(len(table_data[0])):
    tbl[0, j].set_facecolor('#2c3e50')
    tbl[0, j].set_text_props(color='white', fontweight='bold')
for i in range(1, len(table_data)):
    for j in range(len(table_data[0])):
        tbl[i, j].set_facecolor('#ecf0f1' if i % 2 == 0 else 'white')

axes[1].set_title("Результати передбачення", fontsize=12, fontweight='bold')

plt.suptitle("Завдання 4: Передбачення кластерів для нових квітів Iris",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("new_flowers_prediction.png", dpi=150, bbox_inches='tight')
plt.close()

print("✓ Завдання 4 виконано")
print("\nРезультати передбачення для нових квітів:")
for i, pred in enumerate(predictions):
    print(f"  Квітка {i+1} {new_flowers[i]}: Кластер {pred} ({flower_names[pred]})")

# =====================================================================
# ПІДСУМКИ
# =====================================================================
print("\n" + "="*60)
print("ВІДПОВІДІ НА ЗАПИТАННЯ ДЛЯ РОЗДУМІВ")
print("="*60)
print("""
1. Який алгоритм найкраще підходить для лінійно розділених даних?
   → K-Means. Він швидкий і ефективний, коли кластери мають
     приблизно сферичну форму та порівнянний розмір.

2. Чому K-Means погано працює з даними у формі півмісяців?
   → K-Means ділить простір за відстанню до центроїдів, тому
     формує опуклі, «кулясті» кластери. Форма «місяців» є
     увігнутою — жоден центроїд не може коректно описати таку
     структуру. DBSCAN натомість шукає щільні зв'язні регіони
     і легко розпізнає довільну форму.

3. Як eps та min_samples впливають на DBSCAN?
   → Менший eps → більше шуму, більше дрібних кластерів.
     Більший eps → кластери зливаються, шуму майже немає.
     Менший min_samples → менш суворе визначення «ядрової» точки,
       більше точок стає частиною кластерів.
     Більший min_samples → лише дуже щільні ділянки стають
       кластерами, решта — шум.

4. Чому важливо масштабувати дані перед кластеризацією?
   → Більшість алгоритмів (K-Means, DBSCAN, Agglomerative)
     спираються на евклідову відстань. Якщо ознаки мають різні
     масштаби (напр., 0–1 vs 0–1000), ознака з більшим діапазоном
     домінуватиме над рештою і спотворить результат.
     StandardScaler зводить усі ознаки до μ=0, σ=1.

5. Коли використовувати кожен алгоритм?
   - K-Means: відомa кількість кластерів, дані лінійно відділені,
     великі датасети (O(nkd)).
   - DBSCAN: довільна форма кластерів, є шум/аномалії, кількість
     кластерів невідома заздалегідь.
   - Agglomerative: ієрархічна структура даних, потрібна дендрограма,
     невеликі датасети.
""")