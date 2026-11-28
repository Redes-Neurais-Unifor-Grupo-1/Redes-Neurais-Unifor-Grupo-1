"""Arquiteturas próprias, sem pré-treinamento e com saídas em logits."""

from torch import nn

"""É um perceptron de múltiplas camadas para classificação de imagens.

Recebe uma foto que se transforma em um vetor de 36.864 números e a rede perde a noção de vizinhança, 
ou seja, cada valor é tratado de forma independente e com pesos próprios, por isso não aproveita a estrutura da imagem.


Em seguida passa por duas camadas ocultas (de 128 e 64 neurônios). Por esse motivo, maior parte dos parâmetros ficam na primeira camada,
devido as ligações dos 36.864 valores de entrada aos 128 neurônios.
O ReLU zera valores negativos, o que permite à rede aprender além de contas lineares.
No próximo passo, o Dropout desliga 30% dos neurônios durante o treino, para evitar que a rede decore as fotos.
A saída são 6 notas (logits), uma por classe, sem softmax, porque a CrossEntropyLoss já aplica isso no treino.
"""
class MLP(nn.Sequential):
    def __init__(self, width: int = 128, height: int = 96, classes: int = 6, dropout: float = 0.3):
        super().__init__(
            nn.Flatten(),
            nn.Linear(3 * height * width, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, classes),
        )


"""É uma rede convolucional para classificação de imagens.
Três blocos procuram padrões em pedaços pequenos da imagem, usando os mesmos filtros, por isso precisa de poucos pesos.
A primeira convolução tem stride 2 para reduzir a imagem logo no início e diminuir o custo.

O global average pooling tira a média de cada um dos 64 mapas, então sobram 64 números
qualquer que seja o tamanho da entrada. Por isso a rede tem 24.198 parâmetros em 128, 256 e 512,
e o que muda entre as resoluções é só o custo de cálculo.
Em seguida, vêm o dropout (só no treino) e a camada final com 6 notas (logits), sem softmax.
"""
class CNN(nn.Sequential):
    """GAP mantém os mesmos 24.198 parâmetros em todas as resoluções."""

    def __init__(self, classes: int = 6, dropout: float = 0.3):
        super().__init__(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, classes),
        )


"""Cria o modelo a partir da configuração do experimento.
Faz a leitura do campo architecture ('mlp' ou 'cnn') e devolve a rede correspondente.
A MLP recebe largura e altura porque o tamanho da entrada depende delas; a CNN não, por causa do global average pooling.
Se o nome da arquitetura for desconhecido, então vai dar erro em vez de escolher um modelo por conta própria.
"""
def build_model(config: dict):
    dropout = config.get("dropout", 0.3)
    if config["architecture"] == "mlp":
        return MLP(config["image_width"], config["image_height"], dropout=dropout)
    if config["architecture"] == "cnn":
        return CNN(dropout=dropout)
    raise ValueError(f"Arquitetura desconhecida: {config['architecture']}")

"""Conta quantos parâmetros o modelo tem. Dá os 4.727.366 da MLP e os 24.198 da CNN."""
def parameter_count(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


