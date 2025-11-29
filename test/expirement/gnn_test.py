import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleGCN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, adj):
        # 第一层：邻居特征聚合 + 线性变换 + ReLU
        h = torch.mm(adj, x)  # 聚合邻居特征
        h = self.fc1(h)
        h = F.relu(h)

        # 第二层：聚合 + 输出
        h = torch.mm(adj, h)
        h = self.fc2(h)
        return h


# 节点特征：4个节点，每个节点2维特征
x = torch.tensor([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=torch.float32)

# 邻接矩阵（含自环）
adj = torch.tensor(
    [[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.float32
)

# 标签：节点分类
y = torch.tensor([0, 0, 1, 1], dtype=torch.long)


# 初始化模型
model = SimpleGCN(input_dim=2, hidden_dim=4, output_dim=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

# 训练
for epoch in range(100):
    optimizer.zero_grad()
    out = model(x, adj)
    loss = loss_fn(out, y)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 20 == 0:
        pred = out.argmax(dim=1)
        acc = (pred == y).float().mean()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Acc: {acc:.4f}")


with torch.no_grad():
    out = model(x, adj)
    pred = out.argmax(dim=1)
    print("预测类别：", pred)
