import torch
from torch_geometric.datasets import Planetoid
from gcn_approach import GcnOverCora
from gat_approach import GatOverCora


dataset=Planetoid(root='./dataset/', name='Cora')

gcnmodel=GcnOverCora(in_channels=dataset.num_node_features, hidden_channels=16, out_channels=dataset.num_classes)
gatmodel=GatOverCora(in_channels=dataset.num_node_features, hidden_channels=8, out_channels=dataset.num_classes, heads=8)
data=dataset[0]
gcnoptimizer=torch.optim.Adam(gcnmodel.parameters(), lr=0.01, weight_decay=5e-4)
gatoptimizer=torch.optim.Adam(gatmodel.parameters(), lr=0.01, weight_decay=5e-4)



for epoch in range(200):
    gcnmodel.train()
    gcnoptimizer.zero_grad()
    out=gcnmodel(data.x, data.edge_index)
    loss=torch.nn.functional.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    gcnoptimizer.step()

    gcnmodel.eval()
    _, pred=out.max(dim=1)
    correct=int(pred[data.test_mask].eq(data.y[data.test_mask]).sum().item())
    acc=correct/int(data.test_mask.sum())
    print(f'Epoch: {epoch+1}, Loss: {loss.item():.4f}, Test Accuracy: {acc:.4f}')

    if(epoch+1)%100==0:
        torch.save(gcnmodel.state_dict(), f'./models/gcn_model_epoch_{epoch+1}.pt')




for epoch in range(200):
    gatmodel.train()
    gatoptimizer.zero_grad()
    out=gatmodel(data.x, data.edge_index)
    loss=torch.nn.functional.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    gatoptimizer.step()

    gatmodel.eval()
    _, pred=out.max(dim=1)
    correct=int(pred[data.test_mask].eq(data.y[data.test_mask]).sum().item())
    acc=correct/int(data.test_mask.sum())
    print(f'Epoch: {epoch+1}, Loss: {loss.item():.4f}, Test Accuracy: {acc:.4f}')

    if(epoch+1)%100==0:
        torch.save(gatmodel.state_dict(), f'./models/gat_model_epoch_{epoch+1}.pt')

