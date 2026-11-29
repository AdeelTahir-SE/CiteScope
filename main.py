import torch
from torch_geometric.datasets import Planetoid
from gcn_approach import GcnOverCora



dataset=Planetoid(root='./dataset/', name='Cora')
print(f'Dataset: {dataset}: {dataset.num_samples} samples, {dataset.num_node_features} node features, {dataset.num_classes} classes')

model=GcnOverCora(in_channels=dataset.num_node_features, hidden_channels=16, out_channels=dataset.num_classes)
data=dataset[0]
optimizer=torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    out=model(data.x, data.edge_index)
    loss=torch.nn.functional.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    model.eval()
    _, pred=out.max(dim=1)
    correct=int(pred[data.test_mask].eq(data.y[data.test_mask]).sum().item())
    acc=correct/int(data.test_mask.sum())
    print(f'Epoch: {epoch+1}, Loss: {loss.item():.4f}, Test Accuracy: {acc:.4f}')

    if(epoch+1)%10==0:
        torch.save(model.state_dict(), f'model_epoch_{epoch+1}.pt')

