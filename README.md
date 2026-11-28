# Classificação de resíduos no TrashNet com MLP e CNN

Trabalho final de Redes Neurais Artificiais (Unifor), **Grupo 1**.

Repositório: [Redes-Neurais-Unifor-Grupo-1](https://github.com/Redes-Neurais-Unifor-Grupo-1/Redes-Neurais-Unifor-Grupo-1)

Neste projeto treinamos seis redes do zero para classificar fotos do TrashNet em seis classes (glass, paper, cardboard, plastic, metal e trash). A ideia foi responder três perguntas: a CNN é melhor que a MLP nas mesmas condições? Pesos de classe ajudam a classe trash, que tem poucas fotos? Vale a pena treinar a CNN com imagens maiores?

Resumo do que encontramos: a CNN 128 × 96 sem pesos foi a escolhida pela validação (F1 macro 0,633) e, no teste, acertou 238 de 380 imagens (acurácia 62,6%, F1 macro 0,594). Os pesos de classe e as resoluções maiores pioraram o resultado. A discussão completa está no artigo.

## O que tem em cada pasta

| Pasta / arquivo | Conteúdo |
| :---- | :---- |
| `docs/artigo.pdf` | Artigo entregue no AVA (10 páginas) |
| `docs/artigo.md` | Texto do artigo em Markdown, gerado junto com o PDF |
| `docs/metadata.json` | Título, integrantes, matrículas e link usados na primeira página do artigo |
| `notebooks/01_analise_exploratoria.ipynb` | Inspeção dos dados, distribuição das classes, exemplos e tratamentos |
| `notebooks/02_resultados.ipynb` | Métricas, tabelas, curvas, matrizes de confusão e análise dos erros |
| `src/` | Scripts de download, preparação, treino, busca, avaliação, gráficos e artigo |
| `configs/experiments.json` | Configuração dos seis experimentos |
| `data/` | Auditoria (`audit.json`), divisão (`splits.csv`, `train.csv`, `val.csv`, `test.csv`) e protocolo |
| `artifacts/runs/<id>/` | Modelo salvo (`best.pt`), configuração, histórico, métricas e previsões de cada experimento |
| `artifacts/search/` | Busca da taxa de aprendizagem da MLP (feita antes do teste) |
| `artifacts/selection.json` | Modelo escolhido pela validação, registrado antes de abrir o teste |
| `artifacts/tables/`, `artifacts/figures/` | Tabelas e figuras usadas no artigo |
| `tests/` | Testes automáticos do protocolo |

## Os seis experimentos

| ID | Modelo | Entrada (largura × altura) | Pesos de classe |
| :---- | :---- | :---- | :---- |
| `mlp_128` | MLP | 128 × 96 | Não |
| `mlp_128_weighted` | MLP | 128 × 96 | Sim |
| `cnn_128` | CNN | 128 × 96 | Não |
| `cnn_128_weighted` | CNN | 128 × 96 | Sim |
| `cnn_256` | CNN | 256 × 192 | Não |
| `cnn_512` | CNN | 512 × 384 | Não |

- **MLP:** a imagem vira um vetor RGB, passa por camadas de 128 e 64 neurônios (ReLU, dropout 0,3) e termina em seis saídas.  
- **CNN:** três blocos de convolução com 16, 32 e 64 filtros (BatchNorm, ReLU e pooling), global average pooling, dropout 0,3 e seis saídas. Por causa do global average pooling, ela tem os mesmos 24.198 parâmetros nas três resoluções.  
- **Treino:** Adam, lote 32, no máximo 30 épocas, paciência 7, semente 42, CPU com 4 threads. Guardamos o checkpoint de maior F1 macro de validação.  
- **Taxa de aprendizagem:** a CNN usa 0,001. Na MLP essa taxa não funcionou, então testamos 0,001, 0,0003 e 0,0001 só na validação e ficamos com 0,0001 (registros em `artifacts/search/`).  
- **Pesos de classe:** `peso = N_treino / (6 × n_classe_treino)`, calculados apenas com o treino.

## Instalação

Rode tudo a partir da raiz do projeto (a pasta que tem `src/` e `configs/`). O código usa só CPU.

Usamos **Python 3.14**. As versões exatas estão em `requirements.txt` (e todas as dependências instaladas, em `requirements-lock.txt`):

```sh
python3.14 -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

Principais bibliotecas: torch 2.14.1 (CPU), numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, pillow 13.0.0, reportlab 5.0.1.

Se não for possível usar Python 3.14, dá para usar Python 3.11 ou mais novo com versões compatíveis (os resultados podem variar um pouco entre versões):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-portable.txt
```

## Dados

Usamos somente o `dataset-resized.zip` do TrashNet (2.527 imagens de 512 × 384). Não use a versão do visualizador do Hugging Face, porque ela mistura outras imagens e muda a contagem.

```sh
python -m src.download --root .
python -m src.prepare --root .
```

O `download` baixa o ZIP do [Hugging Face](https://huggingface.co/datasets/garythung/trashnet/blob/main/dataset-resized.zip) e confere o SHA-256:

```
c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c
```

Se o download falhar, baixe o arquivo manualmente, salve em `data/raw/dataset-resized.zip` e rode os comandos de novo.

O `prepare` confere integridade, tamanho e canais das imagens, procura duplicatas, grava os CSVs da divisão e gera as imagens nas três resoluções (RGB, Lanczos, pixels divididos por 255). Não usamos aumento de dados. O ZIP e as imagens geradas não vão para o GitHub; eles ocupam cerca de 2 GB.

### Divisão dos dados

Divisão estratificada 70/15/15 com semente 42:

| Classe | Total | Treino | Validação | Teste |
| :---- | ----: | ----: | ----: | ----: |
| glass | 501 | 350 | 75 | 76 |
| paper | 594 | 416 | 89 | 89 |
| cardboard | 403 | 282 | 61 | 60 |
| plastic | 482 | 337 | 72 | 73 |
| metal | 410 | 287 | 61 | 62 |
| trash | 137 | 96 | 21 | 20 |
| **Total** | **2.527** | **1.768** | **379** | **380** |

Na auditoria apareceram três pares de imagens idênticas com rótulos diferentes. Para não ter uma cópia no treino e outra na avaliação, colocamos os três pares no treino trocando `plastic332.jpg` (que estava na validação) por `plastic1.jpg`. As contagens não mudaram. Os detalhes estão em `data/audit.json`.

## Avaliar os modelos sem treinar de novo

Os seis `best.pt` já estão em `artifacts/runs/<id>/`. Depois de instalar o ambiente e preparar os dados:

```sh
python -m src.evaluate --root .
python -m src.reporting --root .
python -m src.article --root .
```

- `evaluate` carrega os seis modelos e recalcula as previsões no conjunto de teste.  
- `reporting` refaz as tabelas e figuras.  
- `article` gera de novo `docs/artigo.pdf` e `docs/artigo.md`.

Nenhum desses comandos treina modelos. Também é possível abrir os notebooks (Jupyter ou VS Code), escolher o Python do ambiente e executar todas as células em ordem.

## Treinar do zero

```sh
python -m src.train --root .                          # os seis experimentos
python -m src.train --root . --experiment cnn_512     # apenas um
```

Cada experimento roda em um processo separado. Ao final, o script grava `artifacts/selection.json` com o modelo de maior F1 macro de validação, antes de qualquer avaliação no teste. Se um treino for interrompido, basta rodar o mesmo comando: ele continua a partir do `last.pt` (esse arquivo fica só na máquina local e não vai para o GitHub).

Para refazer o projeto inteiro, incluindo a busca da taxa da MLP, use uma pasta nova com a configuração inicial (`artifacts/search/initial_experiments.json` copiada para `configs/experiments.json`) e rode:

```sh
python -m src.download --root .
python -m src.prepare --root .
python -m src.train --root .
python -m src.search --root .
python -m src.train --root .
python -m src.evaluate --root .
python -m src.reporting --root .
python -m src.article --root .
```

Para conferir o protocolo sem treinar: `python -m pytest -q`.

## Arquivos salvos por experimento

Em `artifacts/runs/<id>/`:

- `best.pt`: pesos da melhor época de validação, com configuração, época e semente  
- `config.json`, `history.csv`, `metrics.json`: configuração, evolução por época, tempo, memória e hardware  
- `validation_predictions.csv` e `test_predictions.csv`: previsões  
- `classification_report.csv`, `confusion_matrix.csv`, `confusion_matrix_percent.csv`: métricas no teste

## Como medimos

- **Métricas:** acurácia, F1 macro e precisão, recall, F1 e suporte por classe (scikit-learn, `zero_division=0`). O F1 macro é a métrica de seleção.  
- **Matrizes:** classe real nas linhas, prevista nas colunas, porcentagem por linha.  
- **Tempo:** soma das épocas (treino e validação) com `perf_counter`, sem contar download e preparação.  
- **Memória:** pico de RSS do processo, medido a cada 100 ms. Não há medida de GPU porque tudo rodou em CPU (Intel Core i3-1125G4, 14,8 GiB de RAM).

## Referências e licença do dataset

O TrashNet foi criado por Gary Thung e Mindy Yang e é distribuído sob [licença MIT](https://github.com/garythung/trashnet/blob/master/LICENSE). As imagens usadas nas figuras pertencem ao dataset.

- YANG, Mindy; THUNG, Gary. [Classification of trash for recyclability status](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf). Stanford, 2016\.  
- THUNG, Gary; YANG, Mindy. [TrashNet](https://github.com/garythung/trashnet). GitHub, 2016\.  
- PASZKE, Adam et al. [PyTorch: an imperative style, high-performance deep learning library](https://papers.neurips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library). NeurIPS, 2019\.  
- PEDREGOSA, Fabian et al. [Scikit-learn: machine learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). JMLR, v. 12, p. 2825-2830, 2011\.  
- KINGMA, Diederik P.; BA, Jimmy. [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR, 2015\.