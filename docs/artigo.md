## Classificação de resíduos no TrashNet: comparação entre MLP e CNN, ponderação de classes e resolução

Grupo 1 João Victor Oliveira Gomes (matrícula 2314720); Cícero Felipe Machado Rebouças (matrícula 2513672); Pedro Henrique Câmara Matos (matrícula 2642404); Francisca Lindelaine Viana Faustino (matrícula 2526839); Juan Riquelme Martins Cavalcante (matrícula 2513749)

GitHub: https://github.com/Redes-Neurais-Unifor-Grupo-1/Redes-Neurais-Unifor-Grupo-1

## Resumo

O presente trabalho tem como objetivo comparar duas arquiteturas de redes neurais, uma perceptron multicamadas (MLP) e uma rede convolucional (CNN), na classificação do material de objetos presentes nas imagens da base TrashNet, a qual possui seis classes. Ao todo foram realizados seis treinamentos, sendo que as duas redes foram treinadas com imagens de 128 x 96 pixels com e sem pesos de classe e posteriormente a CNN sem pesos foi treinada novamente em 256 x 192 e em 512 x 384. A base foi dividida de forma estratificada em 1768 imagens para treino, 379 para validação e 380 para teste, e a escolha do modelo final foi feita apenas pelo F1 macro de validação. O melhor resultado foi obtido pela CNN 128, com acuracia de 62,6% e F1 macro de 0,594 no teste, mesmo possuindo cerca de 195 vezes menos parametros que a MLP. Os pesos de classe pioraram o desempenho das duas arquiteturas e o aumento da resolução também não trouxe melhora, sendo que em 512 x 384 cada época levou 14,8 vezes mais tempo. Todos os resultados apresentados foram obtidos com uma unica semente e uma unica divisão dos dados.

Palavras-chave: redes neurais; classificação de imagens; TrashNet; desequilíbrio de classes; custo computacional.

## 1 Introdução

Atualmente a separação de materiais recicláveis na maioria das cooperativas ainda é realizada de forma manual, onde os trabalhadores precisam identificar cada objeto na esteira. Neste sentido um sistema capaz de reconhecer o material atraves de uma camera poderia auxiliar bastante neste processo, porém esta tarefa possui algumas dificuldades, pois uma garrafa de vidro com rotulo pode ser facilmente confundida com uma garrafa plastica e as caixas de papelão impressas muitas vezes se assemelham mais com papel. Para a realização deste trabalho foi utilizado a base de dados TrashNet (Thung; Yang, [2016]), a qual possui pouco mais de 2,5 mil imagens de objetos isolados sobre um fundo claro. Por se tratar de uma base pequena, foi possível realizar todo o treinamento das redes em um notebook comum, sem a necessidade de GPU, sendo esse o caso do presente trabalho. As arquiteturas utilizadas foram definidas pela propria disciplina. A principal diferença entre elas está no fato de que a MLP recebe a imagem como um vetor de valores, não tendo nenhuma informação sobre a posição dos pixels vizinhos, enquanto a CNN aplica filtros pequenos que percorrem a imagem, aproveitando justamente essa vizinhança. Esperava-se que a CNN apresentasse um resultado superior, porém o objetivo era verificar o tamanho desta diferença na pratica. Além disso a base apresenta um desequilibrio entre as classes, onde trash possui 137 imagens e paper possui 594, motivo pelo qual também foram testados os pesos de classe. Desta forma o trabalho buscou responder três questões. Primeiramente, se a CNN supera a MLP quando as duas recebem a mesma entrada de 128 x 96. Em seguida, o que ocorre com a classe trash e com as demais quando a função de perda passa a dar maior importancia as classes menores. E por fim, se o uso de imagens maiores na CNN compensa o custo computacional adicional. Nenhuma das redes utilizou pesos pré-treinados. A metrica principal adotada foi o F1 macro, visto que na acurácia simples uma classe pequena como trash praticamente não influencia no resultado.


## 2 Materiais e métodos

Foi utilizado o arquivo dataset-resized.zip, que corresponde ao arquivo indicado no enunciado e contém 2.527 imagens. Durante todo o trabalho as classes foram mantidas na mesma ordem, sendo elas glass, paper, cardboard, plastic, metal e trash, com 501, 594, 403, 482, 410 e 137 imagens respectivamente, ou seja, a classe paper possui pouco mais de quatro vezes a quantidade de imagens de trash. Antes de iniciar os treinamentos foi executado um script que abriu todas as imagens, não sendo encontrado nenhum arquivo corrompido. Todas as

imagens estão em RGB e possuem 512 x 384 pixels.

- 2.1 Divisão dos dados e pré-processamento

A divisão entre treino, validação e teste foi feita através da função train_test_split do scikit-learn, utilizando estratificação e semente 42. Inicialmente foram separados 70% das imagens para treino e o restante foi dividido em duas metades, resultando em 1768, 379 e 380 imagens. Também foi salvo para cada imagem um hash SHA-256 do arquivo e outro dos pixels, e a partir da comparação desses hashes foi possivel identificar três pares de imagens identicas porém com rótulos diferentes (glass115 e metal91, glass176 e plastic152, glass389 e plastic332). Como não havia como saber qual dos rótulos estava correto, optou-se por não alterar os mesmos. A principal preocupação era que uma das copias ficasse no treino e a outra na validação, por isso a imagem plastic332, que havia sido separada para validação, foi trocada pela plastic1, fazendo com que os três pares ficassem juntos no treino sem alterar o tamanho de nenhum dos conjuntos. As imagens de 256 x 192 e 128 x 96 foram geradas a partir da imagem original, convertida para RGB e reduzida utilizando interpolação Lanczos. Para a normalização seguiu-se a sugestão do enunciado, apenas dividindo os valores dos pixels por 255, sem o calculo de média ou desvio padrão. Não foi utilizado aumento de dados nem reamostragem, e a classe trash foi mantida em todos os experimentos. Todo esse preparo foi realizado antes dos treinamentos e portanto não foi considerado no tempo medido. Como foi utilizado o

PyTorch, a entrada da rede fica no formato lote x canais x altura x largura.

## 2.2 Arquiteturas e treinamento

A MLP recebe a imagem de 128 x 96 em RGB transformada em um vetor de 36.864 valores, o qual passa por uma camada densa de 128 neuronios e em seguida por outra de 64, ambas com ativação ReLU e dropout de 0,3, até a camada de saída com seis neurônios. A rede possui 4.727.366 parâmetros, sendo que praticamente todos se encontram na ligação entre a entrada e a primeira camada. Já a CNN é composta por três blocos semelhantes, cada um contendo uma convolução 3 x 3 (com 16, 32 e 64 filtros), BatchNorm, ReLU e max-pooling 2 x 2, sendo que na primeira convolução foi utilizado passo 2 para reduzir o tamanho da imagem logo no inicio. Ao final foi adicionado um global average pooling, dropout de 0,3 e a camada de saída. A utilização do pooling global teve como objetivo manter a rede com os mesmos 24.198 parametros nas três resoluções, de modo que a comparação entre elas dependesse somente do tamanho da entrada. O código foi desenvolvido em PyTorch (Paszke et al., 2019), e para a manipulação dos dados e geração dos gráficos foram utilizadas as bibliotecas NumPy (Harris et al., 2020), pandas (McKinney, 2010), Matplotlib (Hunter, 2007) e Pillow (2026). O otimizador escolhido foi o Adam (Kingma; Ba, 2015), o qual ajusta a taxa de aprendizagem de cada peso durante o treinamento e normalmente apresenta bons resultados sem a necessidade de muitos ajustes. Em todos os casos foi utilizado lote de 32 imagens, pois esse tamanho coube na memoria inclusive em 512 x 384, e a função de perda utilizada foi a entropia cruzada calculada sobre os logits. Cada treinamento poderia durar até 30 épocas, porém era interrompido caso o F1 macro de validação ficasse sete épocas seguidas sem apresentar melhora. Ao final de cada treinamento eram mantidos os pesos da época que obteve o maior F1 macro de validação, e em caso de empate a de menor perda. Nos experimentos com pesos de classe, cada classe c recebeu o peso N / (6 x n(c)), onde N é o total de imagens de treino e n(c) a quantidade de imagens de treino da classe c, fazendo com que trash ficasse com o maior peso. Com excessão dos pesos, os dois treinamentos de cada par foram identicos,

inclusive na inicialização e na ordem dos lotes. A extensão opcional utilizando YOLO não foi realizada.


*Tabela 1 - Busca da taxa de aprendizagem da MLP sem pesos, feita só com a validação e antes do teste.*

| Taxa Adam | F1 macro val. | Época salva / total | Tempo total (s) |
| --- | --- | --- | --- |
| 0,0001 | 0,383 | 23/30 | 79,4 |
| 0,0003 | 0,128 | 3/10 | 24,6 |
| 0,0010 | 0,063 | 1/8 | 16,5 |

Fonte: elaborado pelos autores.

No primeiro teste foi utilizada a taxa de 0,001 nas duas redes. Para a CNN o resultado foi bom, porém a MLP praticamente não aprendeu e o treinamento foi interrompido na oitava época. Por esse motivo foram testadas taxas menores, observando somente a validação (Tabela 1), sendo escolhida a taxa de 0,0001, e os treinamentos finais da MLP foram refeitos do zero. Como a CNN continuou com 0,001, é possível que parte da diferença entre as duas redes seja devido a taxa de aprendizagem e não apenas a arquitetura.

## 2.3 Avaliação e custo

O conjunto de teste só foi utilizado após o termino dos seis treinamentos, quando o modelo escolhido pela validação já estava registrado. As métricas foram calculadas com o scikit-learn (Pedregosa et al., 2011), considerando sempre os seis rótulos e zero_division=0, o que faz com que a precisão de uma classe que nunca foi prevista seja igual a zero. O F1 macro corresponde a média simples do F1 das seis classes. Em relação ao tempo, foi somada a duração de cada época (treino e validação) medida com perf_counter. Cada treinamento foi executado em um processo separado, o que possibilitou medir a memoria através do pico de RSS, lido a cada

100 ms.

## 3 Resultados

## 3.1 Análise exploratória

Conforme pode ser observado na Figura 1, a divisão estratificada manteve as proporções das classes nos três conjuntos, sendo paper sempre a maior classe e trash a menor, com apenas 20 imagens no teste. Através dos exemplos apresentados na Figura 2, todos retirados do treino, é possivel perceber a dificuldade da tarefa, visto que dentro de uma mesma classe existem objetos com cores, formatos e tamanhos bastante diferentes, além de vidros e plasticos transparentes, latas amassadas e embalagens com muito texto. Na Figura 3 é apresentada a mesma imagem nas três resoluções, onde nota-se que em 128 x 96 os detalhes menores, como as letras, praticamente desaparecem.

*Figura 1 - Quantidade de imagens por classe em treino, validação e teste.*

Fonte: elaborado pelos autores com imagens do TrashNet (Thung; Yang, [2016]).

*Figura 2 - Dois exemplos de treino de cada classe.*

Fonte: elaborado pelos autores com imagens do TrashNet (Thung; Yang, [2016]).


*Figura 3 - A mesma imagem nas três resoluções de entrada (largura x altura).*

*x pixels*

*x pixels*

*x pixels*

Fonte: elaborado pelos autores com imagens do TrashNet (Thung; Yang, [2016]).

Os pares repetidos correspondem a apenas seis arquivos, ou 0,24% do total. Manter os dois arquivos de cada par no treino resolve o problema das copias exatas, porém o rótulo errado continua presente, e ainda podem existir imagens muito parecidas do mesmo objeto em conjuntos diferentes que não são detectadas pelos hashes.

## 3.2 Desempenho global e custo computacional

*Tabela 2 - F1 macro de validação e desempenho no teste dos seis experimentos.*

| ID | Modelo | Entrada | Pesos | F1 val. | Acur. teste | F1 teste |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | MLP | 128 x 96 | Não | 0,383 | 42,9% | 0,354 |
| E2 | MLP | 128 x 96 | Sim | 0,334 | 36,3% | 0,303 |
| E3 | CNN | 128 x 96 | Não | 0,633 | 62,6% | 0,594 |
| E4 | CNN | 128 x 96 | Sim | 0,619 | 51,1% | 0,500 |
| E5 | CNN | 256 x 192 | Não | 0,574 | 61,6% | 0,561 |
| E6 | CNN | 512 x 384 | Não | 0,472 | 56,8% | 0,450 |

Fonte: elaborado pelos autores. O modelo selecionado é o de maior F1 de validação, definido antes do teste.

*Tabela 3 - Custo de cada treino: época salva / épocas executadas, tempo e memória.*

| ID | Parâmetros | Modelo MiB | Épocas | Total s | s/época | RSS MiB |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 4.727.366 | 18,04 | 23/30 | 82,9 | 2,8 | 645,1 |
| E2 | 4.727.366 | 18,04 | 8/15 | 37,0 | 2,5 | 643,4 |
| E3 | 24.198 | 0,10 | 10/17 | 48,3 | 2,8 | 572,9 |
| E4 | 24.198 | 0,10 | 8/15 | 32,6 | 2,2 | 571,9 |
| E5 | 24.198 | 0,10 | 10/17 | 127,3 | 7,5 | 969,2 |
| E6 | 24.198 | 0,10 | 11/18 | 756,0 | 42,0 | 2305,3 |

Fonte: elaborado pelos autores. MiB = 220 bytes; o tamanho inclui pesos e metadados do checkpoint.

Todos os treinamentos foram realizados no mesmo notebook, com processador Intel Core i3-1125G4, 14,8 GiB de RAM e quatro threads, sem GPU, utilizando Python 3.14.4, PyTorch 2.14.1+cpu e lote 32. Como a maquina não ficou dedicada somente para esta tarefa, os tempos podem ter sofrido pequenas variações.

De acordo com a Tabela 2, o maior F1 de validação foi obtido pela CNN 128 sem pesos (E3), sendo este o modelo selecionado, o qual também apresentou o melhor resultado no teste. As Figuras 4 e 5 apresentam o comportamento da CNN sem pesos conforme o aumento da resolução.

*Figura 4 - Acurácia e F1 macro no teste da CNN sem pesos em cada resolução.*

Fonte: elaborado pelos autores.


*Figura 5 - Tempo médio por época e tempo total da CNN sem pesos em cada resolução.*

Fonte: elaborado pelos autores.

Em comparação com a CNN 128, as versões de 256 e 512 tiveram uma perda de 3,3 e 14,5 p.p. no F1 macro, enquanto o custo aumentou consideravelmente. Em 512 x 384 cada época ficou 14,8 vezes mais lenta, o treinamento completo levou 15,7 vezes mais tempo e a memoria utilizada foi 4,0 vezes maior.

## 3.3 Desempenho por classe

*Tabela 4 - Precisão (P), recall (R), F1 e suporte (N) no teste. Cada painel corresponde a um ID da Tabela 2.*

| E1 - MLP 128 | P | R | F1 | N | E2 - MLP 128 + pesos | P | R | F1 | N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glass | 0,32 | 0,37 | 0,34 | 76 | glass | 0,00 | 0,00 | 0,00 | 76 |
| paper | 0,38 | 0,64 | 0,47 | 89 | paper | 0,46 | 0,35 | 0,40 | 89 |
| cardboard | 0,82 | 0,62 | 0,70 | 60 | cardboard | 0,42 | 0,67 | 0,52 | 60 |
| plastic | 0,47 | 0,49 | 0,48 | 73 | plastic | 0,32 | 0,70 | 0,44 | 73 |
| metal | 0,26 | 0,08 | 0,12 | 62 | metal | 0,31 | 0,06 | 0,11 | 62 |
| trash | 0,00 | 0,00 | 0,00 | 20 | trash | 0,25 | 0,60 | 0,35 | 20 |
| E3 - CNN 128 | P | R | F1 | N | E4 - CNN 128 + pesos | P | R | F1 | N |
| glass | 0,52 | 0,43 | 0,47 | 76 | glass | 0,36 | 0,62 | 0,45 | 76 |
| paper | 0,65 | 0,84 | 0,73 | 89 | paper | 0,75 | 0,37 | 0,50 | 89 |
| cardboard | 0,98 | 0,70 | 0,82 | 60 | cardboard | 0,94 | 0,73 | 0,82 | 60 |
| plastic | 0,58 | 0,77 | 0,66 | 73 | plastic | 0,67 | 0,40 | 0,50 | 73 |
| metal | 0,55 | 0,39 | 0,45 | 62 | metal | 0,40 | 0,56 | 0,47 | 62 |
| trash | 0,47 | 0,40 | 0,43 | 20 | trash | 0,23 | 0,30 | 0,26 | 20 |
| E5 - CNN 256 | P | R | F1 | N | E6 - CNN 512 | P | R | F1 | N |
| glass | 0,47 | 0,49 | 0,48 | 76 | glass | 0,49 | 0,61 | 0,54 | 76 |
| paper | 0,60 | 0,89 | 0,72 | 89 | paper | 0,58 | 0,90 | 0,70 | 89 |
| cardboard | 0,95 | 0,70 | 0,81 | 60 | cardboard | 0,54 | 0,90 | 0,68 | 60 |
| plastic | 0,64 | 0,74 | 0,69 | 73 | plastic | 0,71 | 0,30 | 0,42 | 73 |
| metal | 0,49 | 0,29 | 0,36 | 62 | metal | 0,78 | 0,23 | 0,35 | 62 |
| trash | 0,67 | 0,20 | 0,31 | 20 | trash | 0,00 | 0,00 | 0,00 | 20 |

Fonte: elaborado pelos autores. Os valores foram arredondados só na apresentação; os CSVs do repositório guardam a precisão completa.

Na MLP, a utilização dos pesos fez com que o recall de trash passasse de 0,000 para 0,600 e o F1 desta classe de 0,000 para 0,353, porém o F1 macro teve uma queda de 5,2 p.p. Já na CNN os pesos não trouxeram melhora nem mesmo para trash, onde o recall caiu de 0,400 para 0,300 e o F1 de 0,432 para 0,261, e o F1 macro teve uma queda de 9,5 p.p.

Em algumas combinações o modelo não previu a classe nenhuma vez (MLP 128 em trash, MLP 128 + pesos em glass e CNN 512 em trash), e como nesses casos a precisão seria uma divisão por zero, a mesma foi registrada como zero. Isso não significa que faltavam exemplos no teste, mas sim que o modelo não conseguiu reconhecer a classe.

Sem os pesos o F1 macro da CNN ficou 24,0 p.p. acima do obtido pela MLP, e com pesos a diferença foi de 19,7 p.p. Vale ressaltar que a CNN 512 acertou 90% das imagens de cardboard, porém quase metade das imagens classificadas por ela como cardboard pertenciam a outras classes, além disso o recall de plastic e metal teve uma queda consideravel em relação a CNN 128.


## 3.4 Curvas de aprendizagem

É importante destacar que a acurácia de treino é medida durante a época, com o dropout ligado (e o BatchNorm em modo de treino no caso da CNN), enquanto a acurácia de validação é medida ao final da época com o dropout desligado. Nos treinamentos com pesos somente a perda de treino é ponderada, portanto as duas curvas de perda não ficam na mesma escala.

*Tabela 5 - Época salva, F1 de validação na época salva e acurácia na última época executada.*

| Experimento | Época salva / total | F1 val. | Acur. treino (última) | Acur. val. (última) |
| --- | --- | --- | --- | --- |
| MLP 128 | 23/30 | 0,383 | 32,4% | 45,4% |
| MLP 128 + pesos | 8/15 | 0,334 | 28,5% | 36,1% |
| CNN 128 | 10/17 | 0,633 | 67,9% | 58,3% |
| CNN 128 + pesos | 8/15 | 0,619 | 63,8% | 54,6% |
| CNN 256 | 10/17 | 0,574 | 64,0% | 48,0% |
| CNN 512 | 11/18 | 0,472 | 63,2% | 44,6% |

Fonte: elaborado pelos autores.

Figura 6 - Perda e acurácia de treino e validação por época: MLP 128, MLP 128 + pesos, CNN 128.

Fonte: elaborado pelos autores.


*Figura 7 - Perda e acurácia de treino e validação por época: CNN 128 + pesos, CNN 256, CNN 512.*

Fonte: elaborado pelos autores.

Na MLP sem pesos a acurácia de treino ficou abaixo da acurácia de validação em quase todas as épocas. Parte disso pode ser explicado pelo dropout, porém outra parte se deve ao fato da rede realmente não ter aprendido bem, visto que mesmo com mais de 4 milhões de parametros a mesma não passou de 35,8% de acerto no treino, o que indica subajuste e não sobreajuste. Com os pesos, a MLP apresentou maior oscilação e foi interrompida mais cedo. Na CNN 128 a perda de treino diminuiu quase continuamente, porém a validação apresentou alguns saltos (as épocas 12 e 14 foram bem piores) e não voltou ao nivel da época 10, que foi a época salva. Nas outras três CNNs o comportamento observado foi parecido, com a perda de treino diminuindo e a de validação subindo e descendo sem acompanhar, e o uso de imagens maiores não tornou o treinamento mais estavel. O treinamento em 512 x 384 foi interrompido após a época 11 e retomado a partir do ultimo checkpoint, com o otimizador e os

geradores aleatórios restaurados, sendo que o tempo em que ficou parado não foi contabilizado.


## 3.5 Matrizes de confusão

Figura 8 - Matrizes de confusão no teste, com contagens e porcentagens por linha; classe real nas linhas e prevista nas colunas.

Fonte: elaborado pelos autores.

Todas as matrizes seguem a mesma ordem de classes, com os acertos na diagonal. Cada porcentagem é calculada em relação ao total da classe real da linha, e devido ao arredondamento algumas linhas podem não totalizar exatamente 100%.

Na CNN 128, as confusões mais frequentes foram de glass para plastic (18 imagens), glass para metal (17 imagens) e metal para glass (13 imagens). Desta forma nota-se que glass, plastic e metal são as classes mais confundidas pela rede, o que já era esperado, visto que se tratam de objetos que brilham ou são transparentes e

que foram fotografados sobre o mesmo fundo claro.

## 4 Discussão

## 4.1 Arquiteturas, pesos de classe e resolução

A comparação entre as arquiteturas foi a que apresentou o resultado mais claro, visto que em 128 x 96 a CNN ficou 24,0 p.p. acima da MLP no F1 macro utilizando cerca de 195 vezes menos parâmetros. As curvas de aprendizagem ajudam a entender este resultado. A MLP não consegue ajustar nem mesmo os dados de treino, pois para ela um mesmo objeto levemente deslocado na imagem representa uma entrada totalmente diferente, enquanto a CNN utiliza os mesmos filtros em toda a imagem e consegue aprender bordas e texturas com poucos pesos. O principal problema da CNN foi a instabilidade na validação, sendo que neste ponto o early stopping foi importante por guardar a melhor época. Em relação aos pesos de classe, esperava-se pelo menos uma melhora na classe trash, o que só aconteceu na MLP, onde o recall de trash passou de zero para 60%. Mesmo assim, a MLP com pesos deixou de prever glass e o F1 de cardboard caiu 18,9 p.p., fazendo com que o F1 macro piorasse. Na CNN nem mesmo trash melhorou, e as classes paper e plastic perderam 23,5 e 15,9 p.p. Acredita-se que o problema esteja na propria classe trash, que possui apenas 96 imagens de treino e reune objetos de materiais diferentes, de forma que aumentar o peso

altera a fronteira de decisão mas não ensina a rede o que é trash.


O teste de resolução também apresentou um resultado contrario ao esperado no inicio do trabalho. Em 512 x 384 a CNN levou 756 s para treinar, contra 48 s em 128 x 96, e ainda obteve um F1 macro 14,5 p.p. menor. Uma possível explicação é que, por se tratar de uma rede pequena e com campo receptivo limitado, na imagem grande ela consegue enxergar apenas partes do objeto antes do pooling global, enquanto na imagem pequena os mesmos filtros cobrem uma parte maior da forma. Portanto, para esta CNN a resolução de 128 x 96 foi a que apresentou a melhor relação entre desempenho e custo.

## 4.2 Erros do modelo selecionado e limitações

A CNN 128 errou 142 das 380 imagens de teste, e na Figura 9 são apresentados os seis erros em que a mesma estava mais confiante, ou seja, aqueles com a maior probabilidade na classe errada.

*Figura 9 - Erros de teste da CNN 128: classe real, classe prevista e probabilidade softmax da classe prevista.*

Fonte: elaborado pelos autores com imagens do TrashNet (Thung; Yang, [2016]).

Varios destes erros podem ser compreendidos observando as imagens. Em plastic364 e metal97 o rótulo com bastante texto ocupa grande parte da imagem, e nos dois casos a rede classificou como paper. A caixa colorida e impressa de cardboard277 também foi classificada como paper, enquanto cardboard33, que apresenta uma superficie branca e lisa, foi classificada como plastic. A imagem glass501 é de uma garrafa transparente com etiqueta, muito semelhante a uma garrafa plastica, e metal37 é o caso mais difícil, pois aparece somente uma parte de um objeto transparente e brilhante, sendo que nem os autores saberiam dizer a classe com certeza. Vale ressaltar que estas explicações são apenas hipóteses, pois não se sabe em quais regiões da imagem a rede se baseou, e as probabilidades do softmax não foram calibradas.

A propria base de dados também apresenta limitações. As imagens possuem um unico objeto, limpo e sobre fundo claro, enquanto em uma esteira de triagem real haveria lixo misturado, sujeira, objetos encobertos e iluminação diferente, portanto o desempenho provavelmente seria menor. Além disso a base é pequena, possui rótulos conflitantes, não informa qual objeto aparece em cada imagem e foi avaliada com uma unica semente e divisão.

## 4.3 Comparação com o estudo de referência

Como referência foi consultado o trabalho que deu origem a base. Yang e Thung (2016) obtiveram 63% de acurácia utilizando um SVM nas seis classes, enquanto a CNN treinada pelos autores ficou em 22%, porém sem a classe trash, que foi retirada por possuir poucas imagens. Os autores também utilizaram uma divisão diferente dos dados e imagens quadradas de 256 x 256 pixels, portanto apesar dos 62,6% obtidos neste trabalho ficarem próximos do SVM, não é possível afirmar que um resultado seja melhor que o outro. O README do repositório menciona cerca de 75% com CNN, porém este valor foi obtido em experimentos realizados após o relatório (Thung; Yang, [2016]).


## 5 Conclusão

Os seis experimentos foram realizados com a mesma divisão, a mesma semente e as seis classes, sendo que o melhor modelo pela validação foi a CNN 128, que obteve no teste 62,6% de acurácia e F1 macro de 0,594. Com relação as questões propostas, a CNN foi muito superior a MLP mesmo utilizando uma fração dos parâmetros, os pesos de classe da forma como foram aplicados pioraram o F1 macro e não ajudaram trash na CNN, e as imagens maiores apenas deixaram o treinamento mais lento. Como trabalhos futuros, a primeira sugestão seria repetir os treinamentos com outras sementes e divisões, visto que com uma unica execução não é possível saber o quanto estes resultados variam. Em seguida seria interessante revisar os rótulos conflitantes e testar aumento de dados e transferência de aprendizagem, lembrando que qualquer alteração deveria ser escolhida pela validação e avaliada em um novo conjunto de

teste, já que o atual já foi utilizado.

## Referências

HARRIS, Charles R. et al. Array programming with NumPy. Nature, v. 585, p. 357-362, 2020. Disponível em: https://doi.org/10.1038/s41586-020-2649-2. Acesso em: 22 out. 2026. HUNTER, John D. Matplotlib: a 2D graphics environment. Computing in Science & Engineering, v. 9, n. 3, p. 90-95, 2007. Disponível em: https://doi.org/10.1109/MCSE.2007.55. Acesso em: 22 out. 2026. KINGMA, Diederik P.; BA, Jimmy. Adam: a method for stochastic optimization. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 3., 2015, San Diego. Proceedings [...]. [S. l.: s. n.], 2015. Disponível em: https://arxiv.org/abs/1412.6980. Acesso em: 21 out. 2026. MCKINNEY, Wes. Data structures for statistical computing in Python. In: PYTHON IN SCIENCE CONFERENCE, 9., 2010. Proceedings [...]. [S. l.], 2010. p. 56-61. Disponível em: https://doi.org/10.25080/Majora-92bf1922-00a. Acesso em: 22 out. 2026. PASZKE, Adam et al. PyTorch: an imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems, v. 32, 2019. Disponível em: https://papers.neurips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library. Acesso em: 21 out. 2026. PEDREGOSA, Fabian et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research, v. 12, n. 85, p. 2825-2830, 2011. Disponível em: https://jmlr.org/papers/v12/pedregosa11a.html. Acesso em: 21 out. 2026. PILLOW. Pillow documentation. Versão 13.0.0. [S. l.], 2026. Disponível em: https://pillow.readthedocs.io/en/stable/. Acesso em: 22 out. 2026. THUNG, Gary; YANG, Mindy. TrashNet. GitHub, [2016]. Repositório e conjunto de dados. Disponível em: https://github.com/garythung/trashnet. Acesso em: 21 out. 2026. YANG, Mindy; THUNG, Gary. Classification of trash for recyclability status. Stanford: Stanford University, 2016. Relatório CS229. Disponível em: https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf. Acesso

em: 21 out. 2026.
