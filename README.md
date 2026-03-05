# Tutorial Prático: Implementando um Perceptron do Zero em Python

**Disciplina:** Inteligência Artificial  
**Aula 02:** Do Perceptron ao Aprendizado de Máquina  
**Professor:** Alexandre "Montanha" de Oliveira  
**Data:** 26/02/2026

---

## Introdução

### O que é um Perceptron?

O **perceptron** é o modelo mais simples de neurônio artificial, criado por Frank Rosenblatt em 1958. Imagine-o como um "tomador de decisões binário": ele recebe várias informações de entrada (inputs), pondera a importância de cada uma, e decide entre duas opções (0/1).

**Analogia do Mundo Real:**  
Pense em um porteiro de uma festa VIP. Ele observa várias características de cada pessoa:

- Está na lista? (peso 0.8)
- Está bem vestida? (peso 0.5)
- Tem convite? (peso 0.9)

Se a soma ponderada dessas características ultrapassar um limite, a pessoa entra. Caso contrário, fica do lado de fora. Esse é exatamente o princípio do perceptron!

---

## Parte 1 — A Matemática do Perceptron

### Componentes

Um perceptron possui quatro elementos essenciais:

| Componente | Descrição | Exemplo |
|---|---|---|
| **Entradas (x)** | Dados que alimentam o neurônio | `x = [1, 0]` |
| **Pesos (w)** | Importância de cada entrada | `w = [0.5, -0.3]` |
| **Bias (b)** | Ajuste adicional ("empurrãozinho") | `b = 0.2` |
| **Ativação** | Regra que transforma z em 0 ou 1 | Função degrau |

### Forward Pass (Processo de Decisão)

**Passo 1 — Calcular a soma ponderada:**

$$z = (x_1 \times w_1) + (x_2 \times w_2) + \ldots + (x_n \times w_n) + b$$

**Passo 2 — Aplicar a função de ativação (degrau):**

$$\hat{y} = f(z) = \begin{cases} 1 & \text{se } z \geq 0 \\ 0 & \text{se } z < 0 \end{cases}$$

**Exemplo numérico:**

Dados: `x = [1, 0]`, `w = [0.5, -0.3]`, `b = 0.2`

```
z = (1 × 0.5) + (0 × -0.3) + 0.2
z = 0.5 + 0 + 0.2
z = 0.7   →   como z ≥ 0, ŷ = 1
```

### Aprendizado (Regra de Atualização de Pesos)

O perceptron aprende corrigindo os pesos sempre que erra:

$$w_{novo} = w_{antigo} + \eta \times (y_{real} - \hat{y}) \times x$$
$$b_{novo} = b_{antigo} + \eta \times (y_{real} - \hat{y})$$

Onde **η (eta)** é a taxa de aprendizado.

**Por que funciona?**

- Se acertou: $(y_{real} - \hat{y}) = 0$ → pesos **não mudam**
- Se errou:   $(y_{real} - \hat{y}) \neq 0$ → pesos são **ajustados na direção correta**

**Exemplo de ajuste:**

| Parâmetro | Valor |
|---|---|
| Peso atual | `w = 0.5` |
| Entrada | `x = 1` |
| Taxa η | `0.1` |
| Esperado | `y = 1` |
| Previsto | `ŷ = 0` (errou!) |

```
w_novo = 0.5 + 0.1 × (1 - 0) × 1
w_novo = 0.5 + 0.1
w_novo = 0.6   ← peso aumentou!
```

---

## Parte 2 — Implementação da Classe Perceptron

A classe encapsula toda a lógica do neurônio em quatro métodos:

- `__init__` — define hiperparâmetros e variáveis internas
- `step_function` — função de ativação degrau (saída binária)
- `predict` — calcula $\hat{y} = f(X \cdot w + b)$
- `fit` — treina o modelo ajustando pesos pelo erro

```python
import numpy as np
import matplotlib.pyplot as plt

# Configurações globais de visualização
plt.rcParams['figure.figsize'] = (10, 6)   # Tamanho padrão das figuras
plt.rcParams['font.size'] = 12             # Tamanho padrão da fonte

# Seed fixa → garante reprodutibilidade dos resultados aleatórios
np.random.seed(42)
```

```python
class Perceptron:
    """
    Implementação do Perceptron de Rosenblatt (1958).
    É o bloco básico de qualquer rede neural — do mais simples ao Deep Learning.
    """

    def __init__(self, learning_rate=0.1, n_iterations=100):
        """
        Inicializa os hiperparâmetros do perceptron.

        learning_rate : taxa de aprendizado η (típico: 0.001 a 1.0)
        n_iterations  : número máximo de épocas de treinamento
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None        # Vetor de pesos w — inicializado no fit()
        self.bias = None           # Escalar b        — inicializado no fit()
        self.errors_history = []   # Erros por época  — usado para análise

    def step_function(self, z):
        """
        Função de Ativação: Função Degrau.

        z >= 0  →  saída = 1  (neurônio ativo)
        z <  0  →  saída = 0  (neurônio silencioso)

        np.where() opera elemento a elemento — aceita escalares e arrays.
        """
        return np.where(z >= 0, 1, 0)

    def predict(self, X):
        """
        Forward Pass: calcula ŷ = f(X·w + b)

        1. np.dot(X, w)  → soma ponderada de todas as amostras de uma vez
        2. + self.bias   → adiciona o deslocamento
        3. step_function → converte em decisão binária
        """
        linear_output = np.dot(X, self.weights) + self.bias
        return self.step_function(linear_output)

    def fit(self, X, y):
        """
        Treina o perceptron pelo algoritmo de Rosenblatt.

        Algoritmo:
          1. Inicializa pesos e bias com zeros
          2. Para cada época:
               Para cada exemplo (x_i, y_i):
                 - Calcula previsão ŷ
                 - erro = y_i - ŷ
                 - Se erro ≠ 0: w += η * erro * x_i  /  b += η * erro
          3. Para se erros = 0 (convergência antecipada)
        """
        n_samples, n_features = X.shape

        # Inicializar pesos e bias com zeros
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.errors_history = []

        print("🎯 Iniciando treinamento...")
        print(f"   Pesos iniciais : {self.weights}")
        print(f"   Bias inicial   : {self.bias}")
        print(f"   Taxa (η)       : {self.learning_rate}")
        print(f"   Amostras       : {n_samples}")
        print("-" * 50)

        errors = 0

        for epoch in range(self.n_iterations):
            errors = 0

            for idx, x_i in enumerate(X):
                # reshape(1,-1) → predict() espera array 2D (batch de 1 amostra)
                prediction = self.predict(x_i.reshape(1, -1))[0]

                # erro: +1 (subestimou), -1 (superestimou), 0 (acertou)
                error = y[idx] - prediction

                if error != 0:
                    update = self.learning_rate * error
                    self.weights += update * x_i   # Regra de Rosenblatt
                    self.bias    += update
                    errors += 1

            self.errors_history.append(errors)

            if (epoch + 1) % 10 == 0:
                print(f"Época {epoch + 1:3d} | Erros: {errors:2d} | "
                      f"Pesos: {self.weights} | Bias: {self.bias:.4f}")

            # Parada antecipada: zero erros = convergência perfeita
            if errors == 0:
                print(f"\n✅ Convergência na época {epoch + 1}!")
                print(f"   Pesos finais: {self.weights}")
                print(f"   Bias final  : {self.bias:.4f}")
                break

        if errors > 0:
            print(f"\n⚠️ Sem convergência — {errors} erros na última época")

        return self
```

---

## Parte 3 — Experimento 1: Porta Lógica AND

A função AND retorna 1 **somente** quando ambas as entradas são 1.

### Tabela Verdade

| $x_1$ | $x_2$ | AND |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | 0 |
| 1 | 0 | 0 |
| 1 | 1 | **1** |

**Separabilidade linear:** O ponto (1,1) está isolado dos demais — uma linha reta **consegue** separá-lo. O problema é **linearmente separável** ✅

```
x₂
 1 │   ×        ●  ← (1,1): classe 1
   │
 0 │   ×    ×      ← (0,0), (0,1), (1,0): classe 0
   └───────────
     0        1  x₁
```

### Código

```python
# Dataset: 4 amostras, 2 features cada
X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_and = np.array([0, 0, 0, 1])

# Instanciar e treinar
perceptron_and = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_and.fit(X_and, y_and)

# Avaliar
predictions_and = perceptron_and.predict(X_and)

# Acurácia = proporção de acertos × 100
accuracy_and = np.mean(predictions_and == y_and) * 100
print(f"Acurácia: {accuracy_and:.2f}%")
```

---

## Parte 4 — Visualização: Fronteira de Decisão e Curva de Aprendizado

### Conceito da Fronteira de Decisão

A fronteira de decisão é a reta onde a soma ponderada vale exatamente zero:

$$w_1 x_1 + w_2 x_2 + b = 0 \quad \Longrightarrow \quad x_2 = \frac{-(w_1 x_1 + b)}{w_2}$$

Tudo acima desta reta → previsão 1. Tudo abaixo → previsão 0.

### Função de Visualização

```python
def plot_decision_boundary(X, y, perceptron, title):
    """
    Plota lado a lado:
      • Esquerda: pontos das classes + fronteira de decisão
      • Direita : curva de aprendizado (erros por época)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]

    # Classe 0 — círculos vermelhos
    ax.scatter(X[y == 0, 0], X[y == 0, 1],
               color='red', marker='o', s=250, edgecolors='black',
               linewidths=2, label='Classe 0', alpha=0.85, zorder=5)
    # Classe 1 — estrelas verdes
    ax.scatter(X[y == 1, 0], X[y == 1, 1],
               color='green', marker='*', s=500, edgecolors='black',
               linewidths=2, label='Classe 1', alpha=0.85, zorder=5)

    # Fronteira de decisão: x2 = -(w1*x1 + b) / w2
    x1_vals = np.linspace(-0.5, 1.5, 200)
    if perceptron.weights[1] != 0:   # evitar divisão por zero
        x2_vals = -(perceptron.weights[0] * x1_vals + perceptron.bias) / perceptron.weights[1]
        ax.plot(x1_vals, x2_vals, 'b-', linewidth=2.5, label='Fronteira de Decisão')

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel('x₁ (Entrada 1)', fontsize=13, fontweight='bold')
    ax.set_ylabel('x₂ (Entrada 2)', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Curva de aprendizado
    ax2 = axes[1]
    epochs = range(1, len(perceptron.errors_history) + 1)
    ax2.plot(epochs, perceptron.errors_history,
             marker='o', linewidth=2, markersize=7, color='steelblue')
    ax2.fill_between(epochs, perceptron.errors_history, alpha=0.2, color='steelblue')
    ax2.set_xlabel('Época', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Número de Erros', fontsize=13, fontweight='bold')
    ax2.set_title('Curva de Aprendizado', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

# Usar para AND
plot_decision_boundary(X_and, y_and, perceptron_and, 'Perceptron — AND')
```

**Interpretação do gráfico:**
- **Linha azul** = fronteira de decisão
- **Acima/direita** da linha → perceptron prevê 1
- **Abaixo/esquerda** da linha → perceptron prevê 0
- **Curva de aprendizado** que chega a zero → convergência ✅

---

## Parte 5 — Experimento 2: Porta Lógica OR

A função OR retorna 1 quando **pelo menos uma** entrada é 1. Também é linearmente separável ✅

### Tabela Verdade

| $x_1$ | $x_2$ | OR |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | **1** |
| 1 | 0 | **1** |
| 1 | 1 | **1** |

### Código

```python
X_or = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_or = np.array([0, 1, 1, 1])

perceptron_or = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_or.fit(X_or, y_or)

predictions_or = perceptron_or.predict(X_or)
accuracy_or = np.mean(predictions_or == y_or) * 100
print(f"Acurácia: {accuracy_or:.2f}%")

plot_decision_boundary(X_or, y_or, perceptron_or, 'Perceptron — OR')
```

---

## Parte 6 — Comparação: AND vs OR

Comparar os pesos aprendidos revela a estratégia interna de cada modelo:

```python
print(f"  {'Parâmetro':<12} {'AND':>10} {'OR':>10}")
print(f"  {'Peso w₁':<12} {perceptron_and.weights[0]:>10.4f} {perceptron_or.weights[0]:>10.4f}")
print(f"  {'Peso w₂':<12} {perceptron_and.weights[1]:>10.4f} {perceptron_or.weights[1]:>10.4f}")
print(f"  {'Bias b':<12} {perceptron_and.bias:>10.4f} {perceptron_or.bias:>10.4f}")

# Gráfico de barras comparativo
fig, ax = plt.subplots(figsize=(9, 5))
labels = ['Peso w₁', 'Peso w₂', 'Bias b']
x_pos = np.arange(len(labels))
w = 0.35

bars1 = ax.bar(x_pos - w/2,
               [perceptron_and.weights[0], perceptron_and.weights[1], perceptron_and.bias],
               w, label='AND', color='steelblue', edgecolor='black', alpha=0.85)
bars2 = ax.bar(x_pos + w/2,
               [perceptron_or.weights[0], perceptron_or.weights[1], perceptron_or.bias],
               w, label='OR',  color='darkorange', edgecolor='black', alpha=0.85)

ax.set_xticks(x_pos)
ax.set_xticklabels(labels, fontsize=12)
ax.set_title('Comparação de Pesos: AND vs OR', fontsize=14, fontweight='bold')
ax.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
ax.legend(fontsize=12)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
```

**Análise:**

- **AND** → pesos grandes, bias **muito negativo**: exige que **ambas** as entradas sejam 1 (precisa de muita evidência para ativar)
- **OR** → pesos menores, bias **menos negativo**: **qualquer** entrada ativa o neurônio (pouca evidência já basta)

---

## Parte 7 — Limitação: Porta Lógica XOR

### O Problema

XOR (ou exclusivo) retorna 1 quando as entradas são **diferentes**.

### Tabela Verdade

| $x_1$ | $x_2$ | XOR |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | **1** |
| 1 | 0 | **1** |
| 1 | 1 | 0 |

**Por que é impossível?**

```
x₂
 1 │  [0]    [1]   ← (0,1): classe 1  |  (1,1): classe 0
   │
 0 │  [0]    [1]   ← (0,0): classe 0  |  (1,0): classe 1
   └──────────── x₁
      0       1
```

Os pontos das duas classes formam um **padrão em xadrez** — nenhuma linha reta os separa. XOR é **não linearmente separável** ❌

**Consequência histórica:** Minsky & Papert (1969) publicaram o livro _"Perceptrons"_ provando matematicamente esta limitação, causando o primeiro **Inverno da IA**.

### Código

```python
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([0, 1, 1, 0])

perceptron_xor = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_xor.fit(X_xor, y_xor)

predictions_xor = perceptron_xor.predict(X_xor)
accuracy_xor = np.mean(predictions_xor == y_xor) * 100
print(f"Acurácia: {accuracy_xor:.2f}%")  # Nunca chegará a 100%

# Curva de aprendizado mostrará erros que nunca chegam a zero
plot_decision_boundary(X_xor, y_xor, perceptron_xor,
                       'Perceptron — XOR (Falha Esperada)')
```

**Observe na curva de aprendizado:** os erros **nunca chegam a zero** — o modelo fica preso em loop, alternando pesos sem encontrar solução.

---

## Parte 8 — Impacto da Taxa de Aprendizado (η)

### Efeito de cada faixa de η

| Faixa de η | Comportamento | Quando usar |
|---|---|---|
| 0.001 – 0.01 | Convergência lenta, passos minúsculos | Dados ruidosos, instabilidade |
| 0.1 | **Equilíbrio ideal** — padrão recomendado | Situação típica |
| 0.5 – 1.0 | Rápido, mas pode oscilar | Problemas simples |

### Código

```python
learning_rates = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
results = []

import io, sys

for lr in learning_rates:
    p = Perceptron(learning_rate=lr, n_iterations=100)

    # Suprimir saída verbose do fit() durante o loop comparativo
    captured = io.StringIO()
    sys.stdout = captured
    p.fit(X_and, y_and)
    sys.stdout = sys.__stdout__

    results.append({
        'lr'          : lr,
        'epochs'      : len(p.errors_history),
        'convergiu'   : p.errors_history[-1] == 0,
        'erros_finais': p.errors_history[-1],
        'model'       : p
    })

# Subplots 2×3 com curvas de aprendizado por taxa
colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db', '#9b59b6']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for idx, r in enumerate(results):
    ax = axes[idx]
    eps = range(1, len(r['model'].errors_history) + 1)
    ax.plot(eps, r['model'].errors_history,
            marker='o', linewidth=2, markersize=5, color=colors[idx])
    ax.fill_between(eps, r['model'].errors_history, alpha=0.15, color=colors[idx])
    ax.set_title(f'η = {r["lr"]}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Época'); ax.set_ylabel('Erros')
    ax.grid(True, alpha=0.3)

plt.suptitle('Impacto da Taxa de Aprendizado η — Dataset AND',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Tabela comparativa
print(f"  {'Taxa (η)':<10} {'Épocas':<10} {'Convergiu?':<14} {'Erros Finais'}")
print("  " + "-" * 52)
for r in results:
    status = "Sim" if r['convergiu'] else "Não"
    print(f"  {r['lr']:<10} {r['epochs']:<10} {status:<14} {r['erros_finais']}")
```

**Regra prática:**

- Comece com **η = 0.1** (padrão)
- Dados ruidosos → reduza para `0.01`
- Convergência muito lenta → aumente para `0.5`
- Problemas complexos → faixa `0.001 – 0.1`

---

## Parte 9 — Do Perceptron ao Deep Learning

### Linha do Tempo

| Ano | Autor(es) | Evento |
|---|---|---|
| 1943 | McCulloch & Pitts | Primeiro modelo matemático de neurônio |
| **1958** | **Frank Rosenblatt** | **PERCEPTRON ← implementamos hoje!** |
| 1969 | Minsky & Papert | Provam limite do XOR → 1º Inverno da IA |
| 1986 | Rumelhart & Hinton | Backpropagation + MLP → **resolve XOR!** |
| 2012 | Krizhevsky | AlexNet: Deep Learning vence ImageNet |
| 2017+ | Vaswani et al. | Transformers → GPT, BERT, ChatGPT |

### Arquitetura: Perceptron vs MLP

```
PERCEPTRON (1 camada):            MLP (2+ camadas):

x₁ ─────┐                        x₁ ──┬── h₁ ──┐
         ├──→ Σ ──→ f() ──→ ŷ          │         ├──→ ŷ
x₂ ─────┘                        x₂ ──┼── h₂ ──┘
                                        │
✅ AND, OR, NOT                         └── h₃
❌ XOR
                                  ✅ AND, OR, NOT, XOR
                                  ✅ Qualquer problema!
```

### Por que MLP resolve XOR?

A camada oculta **transforma o espaço de entrada** em um novo espaço onde o XOR se torna linearmente separável. Simulando:

- **h₁ = OR(x₁, x₂)** → nova coordenada 1
- **h₂ = AND(x₁, x₂)** → nova coordenada 2

No espaço `(h₁, h₂)`, os pontos do XOR ficam assim:

| Entrada | h₁=OR | h₂=AND | XOR |
|:---:|:---:|:---:|:---:|
| (0,0) | 0 | 0 | 0 |
| (0,1) | 1 | 0 | 1 |
| (1,0) | 1 | 0 | 1 |
| (1,1) | 1 | 1 | 0 |

Uma linha horizontal `h₂ = 0.5` separa perfeitamente as classes! ✅

### Código da visualização

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

cores   = ['red'  if l == 0 else 'green' for l in y_xor]
marcas  = ['o'    if l == 0 else '*'     for l in y_xor]
tamanho = [250    if l == 0 else 500     for l in y_xor]

# Gráfico 1: espaço original — não separável
ax1 = axes[0]
for i, (pt, c, m, s) in enumerate(zip(X_xor, cores, marcas, tamanho)):
    ax1.scatter(pt[0], pt[1], color=c, marker=m, s=s,
                edgecolors='black', linewidths=2, zorder=5)
    ax1.annotate(f'XOR={y_xor[i]}', pt, textcoords='offset points',
                 xytext=(8, 8), fontsize=11)
ax1.set_title('XOR — Espaço Original\n(Não Separável ❌)', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)

# Gráfico 2: espaço da camada oculta — separável!
X_hidden = np.array([[0, 0], [1, 0], [1, 0], [1, 1]])  # (OR, AND)
ax2 = axes[1]
for i, (pt, c, m, s) in enumerate(zip(X_hidden, cores, marcas, tamanho)):
    ax2.scatter(pt[0], pt[1], color=c, marker=m, s=s,
                edgecolors='black', linewidths=2, zorder=5)
    ax2.annotate(f'XOR={y_xor[i]}', pt, textcoords='offset points',
                 xytext=(8, 8), fontsize=11)

# Esta linha horizontal separa perfeitamente as classes no novo espaço
ax2.plot([-0.5, 1.5], [0.5, 0.5], 'b-', linewidth=2.5, label='Fronteira')
ax2.set_xlabel('h₁ = OR(x₁, x₂)', fontsize=13, fontweight='bold')
ax2.set_ylabel('h₂ = AND(x₁, x₂)', fontsize=13, fontweight='bold')
ax2.set_title('XOR — Espaço da Camada Oculta\n(Separável ✅)', fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.suptitle('Por que MLP resolve XOR? — Transformação de Espaço',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## Resumo: O Que Você Aprendeu

| # | Conceito | Descrição |
|---|---|---|
| 1 | Neurônio artificial | Unidade básica que processa informação ponderada |
| 2 | Arquitetura do perceptron | Entradas → Pesos → Soma → Ativação → Saída |
| 3 | Função degrau | Converte $z$ em decisão binária (0 ou 1) |
| 4 | Regra de aprendizado | $w = w + \eta \cdot (y - \hat{y}) \cdot x$ |
| 5 | Separabilidade linear | AND/OR: resolúveis ✅ — XOR: impossível ❌ |
| 6 | Taxa de aprendizado η | Controla velocidade e estabilidade do treinamento |
| 7 | Fronteira de decisão | Hiperplano que separa as classes |
| 8 | Limite histórico | Inverno da IA (1969) motivou o desenvolvimento dos MLPs |
| 9 | Conexão com Deep Learning | Perceptron = átomo de todas as redes neurais modernas |

## Exercícios

**Nível Básico:**

1. Treine o perceptron com **NAND**: `y = [1, 1, 1, 0]` — ele converge?
2. Treine com **NOR**: `y = [1, 0, 0, 0]` — plote a fronteira de decisão
3. Use η = 0.5 no AND e compare a velocidade de convergência com η = 0.1

**Nível Intermediário:**

4. Crie um dataset com **3 features** e treine o perceptron
5. Adicione ruído gaussiano: `X + np.random.normal(0, 0.1, X.shape)` — ainda converge?
6. Substitua `step_function` pela **sigmoid**: $\sigma(z) = 1 / (1 + e^{-z})$

**Nível Avançado:**

7. Implemente o **ADALINE** (usa ativação linear no treino, degrau só na predição)
8. Construa uma **MLP simples** com 1 camada oculta e resolva o XOR
9. Adicione **regularização L2**: `self.weights -= lr * lambda_ * self.weights` a cada época

---

## Recursos Recomendados

**Livros (gratuitos online):**

- _Neural Networks and Deep Learning_ — Michael Nielsen → [neuralnetworksanddeeplearning.com](http://neuralnetworksanddeeplearning.com)
- _Deep Learning_ — Goodfellow, Bengio & Courville → [deeplearningbook.org](https://www.deeplearningbook.org)

**Vídeos:**

- 3Blue1Brown — _Neural Networks Series_ (visualizações incríveis)
- StatQuest — _Neural Networks Clearly Explained_
- Andrew Ng — _Machine Learning Course_ (Coursera, gratuito para auditar)

**Ferramentas:**

- `scikit-learn` — `from sklearn.linear_model import Perceptron`
- `TensorFlow` / `PyTorch` — próximos passos após dominar o básico

---

## Próximos Passos — Aula 03

Na próxima aula implementaremos o **MLP (Multi-Layer Perceptron)** com backpropagation e resolveremos definitivamente o problema XOR com uma camada oculta.

---

> _"A jornada de mil camadas começa com um único perceptron."_

**Professor:** Alexandre "Montanha" de Oliveira | **Disciplina:** Inteligência Artificial — 2026/1 | UniBH
