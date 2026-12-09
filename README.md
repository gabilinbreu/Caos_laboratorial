# Caos_laboratorial
# Caos Laboratorial — Baseline

## Sobre o projeto

Este baseline é uma solução de referência para o desafio Caos Laboratorial. Seu objetivo é analisar imagens de placas de Petri e realizar três tarefas:

- Identificar a espécie bacteriana;
- Identificar placas com 300 ou mais colônias (`MAX`);
- Estimar a quantidade de colônias nas demais placas.

## Como funciona

O projeto utiliza OpenCV para extrair características visuais das imagens, transformando-as em dados numéricos.

São extraídas 168 características por imagem, incluindo informações sobre cores, brilho, tons de cinza e bordas.

Esses dados são utilizados por três modelos de Machine Learning:

- **Random Forest Classifier:** classificação das espécies;
- **Random Forest Classifier:** identificação de placas `MAX`;
- **Random Forest Regressor:** estimativa da contagem de colônias.

## Resultados

Os modelos foram avaliados em uma divisão interna do conjunto de treinamento (80% para treino e 20% para validação).

| Tarefa | Métrica | Resultado |
|---|---|---:|
| Classificação de espécies | Macro-F1 | 0,7863 |
| Identificação de MAX | F1-score | 0,7879 |
| Contagem de colônias | MAE | 24,25 |

Após a validação, os modelos foram treinados novamente utilizando todas as 990 imagens de treinamento.

## Como executar

Instale as dependências:

```bash
pip install opencv-python numpy pandas scikit-learn joblib
```

Execute o script:

```bash
python baseline.py
```

O programa extrai as características, treina os modelos e gera o arquivo `baseline_submission.csv` com as previsões para o conjunto de teste.

## Tecnologias

- Python
- OpenCV
- Scikit-learn
- Pandas
- NumPy

## Dataset

Dados baseados no conjunto *Petri Dishes: Digital Images Dataset of E. coli, S. aureus and P. aeruginosa*.

Rodrigues, P. M., Luís, J., & Tavaria, F. K. (2022). *Image analysis semi-automatic system for colony-forming-unit counting*. Bioengineering, 9(7), 271.

https://doi.org/10.3390/bioengineering9070271
