# 导入所需库
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

# ===================== 任务1：数据准备 =====================
# 加载数据集
digits = load_digits()
print("========== 任务1 数据准备 ==========")
print("样本总数量：", digits.data.shape[0])
print("单张图像展平后特征维度：", digits.data.shape[1])
print("原始图像尺寸：8×8")
print("类别标签范围：", np.unique(digits.target))

# 显示部分样本图像
plt.figure(figsize=(8, 6))
for i in range(12):
    plt.subplot(3, 4, i+1)
    plt.imshow(digits.images[i], cmap='gray')
    plt.title(f'Label: {digits.target[i]}')
    plt.axis('off')
plt.suptitle('手写数字样本')
plt.show()

# ===================== 任务2：数据划分 =====================
X = digits.data  # 特征向量 (样本数,64)
y = digits.target  # 标签
# 划分训练集、测试集，测试集占比25%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print("\n========== 任务2 数据划分 ==========")
print(f"训练集样本数：{X_train.shape[0]}")
print(f"测试集样本数：{X_test.shape[0]}")
print("训练集：用于模型训练、学习特征规律")
print("测试集：用于评估模型泛化能力，模拟真实场景预测")

# ===================== 任务3：特征表示说明 =====================
print("\n========== 任务3 特征表示 ==========")
print("8×8图像按行像素依次展开，二维矩阵转为一维64维向量")
print("传统机器学习只能处理结构化一维特征向量，无法直接处理二维图像矩阵")
print("原始像素特征优点：无需人工设计特征、保留全部像素信息；局限：维度高、冗余大、对平移旋转缩放敏感、泛化能力弱")

# ===================== 任务4：模型训练与预测 =====================
# 定义模型列表
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# 存储准确率
acc_dict = {}
print("\n========== 任务4 模型训练结果 ==========")
for name, model in models.items():
    # 训练
    model.fit(X_train, y_train)
    # 预测
    y_pred = model.predict(X_test)
    # 计算准确率
    acc = accuracy_score(y_test, y_pred)
    acc_dict[name] = acc
    print(f"{name} 测试准确率：{acc:.4f}")

# ===================== 任务5：结果比较表格 =====================
print("\n========== 任务5 准确率对比表格 ==========")
print("| 模型 | 测试准确率 |")
print("|------|------------|")
for name, acc in acc_dict.items():
    print(f"| {name} | {acc:.4f} |")

# 找出最高、最低准确率模型
best_model_name = max(acc_dict, key=acc_dict.get)
worst_model_name = min(acc_dict, key=acc_dict.get)
print(f"\n准确率最高模型：{best_model_name}，准确率：{acc_dict[best_model_name]:.4f}")
print(f"准确率最低模型：{worst_model_name}，准确率：{acc_dict[worst_model_name]:.4f}")
print("模型差异明显：SVM、KNN、随机森林效果好；朴素贝叶斯、决策树效果偏弱")
print("差异原因：模型拟合能力、对高维像素特征适配性、是否抗过拟合、概率建模方式不同")

# ===================== 任务6：错误样本分析（选SVM作为优秀模型） =====================
print("\n========== 任务6 错误样本分析（SVM） ==========")
best_model = models["SVM"]
y_pred_svm = best_model.predict(X_test)

# 绘制混淆矩阵
cm = confusion_matrix(y_test, y_pred_svm)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("SVM 混淆矩阵")
plt.xlabel("预测标签")
plt.ylabel("真实标签")
plt.show()

# 找出错误分类样本
error_idx = np.where(y_test != y_pred_svm)[0]
print(f"测试集错误样本总数：{len(error_idx)}")

# 展示前8个错误样本
plt.figure(figsize=(8, 6))
for i, idx in enumerate(error_idx[:8]):
    plt.subplot(2, 4, i+1)
    # 还原8×8图像
    img = X_test[idx].reshape(8,8)
    plt.imshow(img, cmap='gray')
    plt.title(f'True:{y_test[idx]}\nPred:{y_pred_svm[idx]}')
    plt.axis('off')
plt.suptitle('错误分类样本')
plt.show()

print("易混淆数字：1和7、3和8、5和6等，字形结构相似、像素分布接近，原始像素特征难以区分")
print("误判原因：手写字体形态差异大、相似数字像素模式重叠、原始像素缺乏语义特征")