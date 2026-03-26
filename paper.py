import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from torchvision import models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_rgb = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  
])

transform_gray = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.Grayscale(num_output_channels=3),  
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Carregamento dos datasets
train_emnist = datasets.EMNIST(root='./data', split='letters', train=True, download=True, transform=transform_gray)
test_emnist = datasets.EMNIST(root='./data', split='letters', train=False, download=True, transform=transform_gray)
train_cifar10 = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_rgb)
test_cifar10 = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_rgb)
train_cifar100 = datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_rgb)
test_cifar100 = datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_rgb)


batch_size = 64
dataloaders = {
    "EMNIST": {
        "train": DataLoader(train_emnist, batch_size=batch_size, shuffle=True),
        "test": DataLoader(test_emnist, batch_size=batch_size, shuffle=False)
    },
    "CIFAR10": {
        "train": DataLoader(train_cifar10, batch_size=batch_size, shuffle=True),
        "test": DataLoader(test_cifar10, batch_size=batch_size, shuffle=False)
    },
    "CIFAR100": {
        "train": DataLoader(train_cifar100, batch_size=batch_size, shuffle=True),
        "test": DataLoader(test_cifar100, batch_size=batch_size, shuffle=False)
    }
}

# Definição da rede LeNet
class LeNet(nn.Module):
    def __init__(self, num_classes):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)  
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        self.pool = nn.AvgPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

models_dict = {
    "LeNet": lambda num_classes: LeNet(num_classes),
    "MobileNetV2": lambda num_classes: models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1),
    "ResNet18": lambda num_classes: models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
}

num_classes_dict = {"EMNIST": 26, "CIFAR10": 10, "CIFAR100": 100}

# Função de avaliação (ajustada para EMNIST)
def evaluate(model, dataloader, dataset_name=""):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader['test']:
            inputs, labels = inputs.to(device), labels.to(device)
            if dataset_name == "EMNIST":
                labels = labels - 1  
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    return accuracy

# Fine-tuning e treinamento
results = {}
for model_name, model_fn in models_dict.items():
    results[model_name] = {}
    for dataset_name, data in dataloaders.items():
        num_classes = num_classes_dict[dataset_name]
        model = model_fn(num_classes)
        
        if model_name == "ResNet18":
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            for param in model.parameters():
                param.requires_grad = False
            for param in model.layer4.parameters():  
                param.requires_grad = True
            for param in model.fc.parameters():  
                param.requires_grad = True
        elif model_name == "MobileNetV2":
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)  
            for param in model.parameters():
                param.requires_grad = False
            for param in model.classifier.parameters(): 
                param.requires_grad = True
        
        model.to(device)
        
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
        
        # Treinamento
        epochs = 5
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            for inputs, labels in data['train']:
                inputs, labels = inputs.to(device), labels.to(device)
                if dataset_name == "EMNIST":
                    labels = labels - 1  
                    if labels.max() >= num_classes or labels.min() < 0:
                        print(f"Erro: Rótulos fora do intervalo [0, {num_classes-1}]: {labels.min()} - {labels.max()}")
                        raise ValueError("Rótulos inválidos no EMNIST")
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            print(f"{model_name} | {dataset_name} - Epoch {epoch+1}, Loss: {running_loss / len(data['train'])}")
        
        accuracy = evaluate(model, data, dataset_name)
        results[model_name][dataset_name] = accuracy
        print(f"{model_name} | {dataset_name} - Test Accuracy: {accuracy:.2f}%")

# Exibição dos resultados
print("\nResultados Finais:")
for model_name, datasets in results.items():
    print(f"{model_name}:")
    for dataset_name, accuracy in datasets.items():
        print(f"  {dataset_name}: {accuracy:.2f}%")

print("Treinamento e avaliação concluídos!")