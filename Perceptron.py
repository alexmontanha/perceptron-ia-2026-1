# =============================================================================
#  Tutorial: Implementando um Perceptron do Zero em Python
#  Disciplina : Inteligência Artificial
#  Aula 02    : Do Perceptron ao Aprendizado de Máquina
#  Professor  : Alexandre "Montanha" de Oliveira
#  Data       : 26/02/2026
# =============================================================================
#
#  O que é um Perceptron?
#  ----------------------
#  O perceptron é o modelo mais simples de neurônio artificial (Rosenblatt, 1958).
#  Ele recebe entradas, pondera cada uma por um peso, soma tudo com um bias e
#  decide entre duas classes (0 ou 1) — exatamente como um porteiro que avalia
#  características de uma pessoa antes de deixá-la entrar.
#
#  Matemática básica:
#    Forward pass  : z  = x1*w1 + x2*w2 + ... + xn*wn + b
#    Ativação      : ŷ  = 1 se z >= 0, senão 0   (função degrau)
#    Atualização   : w  = w + η * (y_real - ŷ) * x
#                    b  = b + η * (y_real - ŷ)
#  Onde η (eta) é a taxa de aprendizado.
# =============================================================================


# =============================================================================
# PARTE 1 — Importação de Bibliotecas e Configuração
# =============================================================================
# numpy  : operações matemáticas vetorizadas (produto escalar, arrays, etc.)
# matplotlib : geração de gráficos (fronteira de decisão, curva de aprendizado)

import numpy as np
import matplotlib.pyplot as plt

# Configurações globais de visualização
plt.rcParams['figure.figsize'] = (10, 6)   # Tamanho padrão das figuras
plt.rcParams['font.size'] = 12             # Tamanho padrão da fonte

# Seed fixa → garante que resultados aleatórios sejam reproduzíveis
np.random.seed(42)

print("✅ Bibliotecas carregadas com sucesso!")
print(f"   NumPy versão: {np.__version__}")


# =============================================================================
# PARTE 2 — Implementação da Classe Perceptron
# =============================================================================
# A classe encapsula toda a lógica do neurônio:
#   __init__       → define hiperparâmetros e variáveis internas
#   step_function  → função de ativação degrau (saída binária)
#   predict        → calcula ŷ = f(X·w + b)
#   fit            → treina o modelo ajustando pesos pelo erro

class Perceptron:
    """
    Implementação do Perceptron de Rosenblatt (1958).

    Um neurônio artificial capaz de classificar dados linearmente separáveis.
    É o bloco básico de qualquer rede neural — do mais simples ao Deep Learning.
    """

    def __init__(self, learning_rate=0.1, n_iterations=100):
        """
        Inicializa os hiperparâmetros do perceptron.

        Parâmetros
        ----------
        learning_rate : float
            Taxa de aprendizado η — controla o tamanho do passo de ajuste.
            Valores típicos: 0.001 a 1.0. Padrão recomendado: 0.1.
        n_iterations : int
            Número máximo de épocas (uma época = uma passagem completa
            por todos os dados de treinamento).
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None        # Vetor de pesos w — inicializado no fit()
        self.bias = None           # Escalar b        — inicializado no fit()
        self.errors_history = []   # Erros por época  — usado para análise

    # -------------------------------------------------------------------------
    def step_function(self, z):
        """
        Função de Ativação: Função Degrau (Step Function).

        Transforma a soma ponderada z em uma decisão binária.
          • z >= 0  →  saída = 1  (ativa o neurônio)
          • z <  0  →  saída = 0  (neurônio silencioso)

        np.where(condição, valor_se_true, valor_se_false) funciona elemento
        a elemento, então aceita tanto escalares quanto arrays NumPy.
        """
        return np.where(z >= 0, 1, 0)

    # -------------------------------------------------------------------------
    def predict(self, X):
        """
        Realiza previsões para o conjunto de dados X.

        Processo (Forward Pass):
          1. Produto escalar: X · w   → soma ponderada de cada amostra
          2. Adiciona o bias: + b
          3. Aplica a ativação: step_function(z)

        Parâmetro
        ---------
        X : ndarray de shape (n_amostras, n_features)

        Retorno
        -------
        ndarray de 0s e 1s com shape (n_amostras,)
        """
        # np.dot(X, w) calcula a soma ponderada para todas as amostras de uma vez
        linear_output = np.dot(X, self.weights) + self.bias
        return self.step_function(linear_output)

    # -------------------------------------------------------------------------
    def fit(self, X, y):
        """
        Treina o perceptron usando o algoritmo de Rosenblatt.

        Algoritmo
        ---------
        1. Inicializa pesos e bias com zeros
        2. Para cada época (até n_iterations):
             Para cada exemplo (x_i, y_i):
               • Calcula previsão ŷ
               • Calcula erro = y_i - ŷ
               • Se erro ≠ 0: atualiza w e b
        3. Para antes de n_iterations se erros = 0 (convergência)

        Parâmetros
        ----------
        X : ndarray de shape (n_amostras, n_features)
        y : ndarray de shape (n_amostras,) — rótulos esperados (0 ou 1)

        Retorno
        -------
        self — permite encadeamento: p.fit(X, y).predict(X_test)
        """
        n_samples, n_features = X.shape

        # Inicializar todos os pesos e o bias com zero
        # (poderíamos usar valores aleatórios pequenos, mas zeros funcionam bem)
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.errors_history = []   # Resetar histórico a cada chamada de fit()

        print("🎯 Iniciando treinamento...")
        print(f"   Pesos iniciais : {self.weights}")
        print(f"   Bias inicial   : {self.bias}")
        print(f"   Taxa (η)       : {self.learning_rate}")
        print(f"   Amostras       : {n_samples}")
        print("-" * 50)

        errors = 0  # Garante que a variável existe mesmo se n_iterations=0

        for epoch in range(self.n_iterations):
            errors = 0  # Contagem de erros nesta época

            for idx, x_i in enumerate(X):
                # predict() espera array 2D → reshape(1, -1) adiciona dimensão de batch
                prediction = self.predict(x_i.reshape(1, -1))[0]

                # Erro: +1 (subestimou), -1 (superestimou), 0 (acertou)
                error = y[idx] - prediction

                if error != 0:
                    # Regra de atualização do perceptron:
                    #   w_novo = w_antigo + η * erro * x_i
                    #   b_novo = b_antigo + η * erro
                    update = self.learning_rate * error
                    self.weights += update * x_i
                    self.bias += update
                    errors += 1

            self.errors_history.append(errors)

            # Exibe progresso a cada 10 épocas para não poluir a saída
            if (epoch + 1) % 10 == 0:
                print(f"Época {epoch + 1:3d} | Erros: {errors:2d} | "
                      f"Pesos: {self.weights} | Bias: {self.bias:.4f}")

            # Critério de parada antecipada: zero erros = convergência perfeita
            if errors == 0:
                print(f"\n✅ Convergência na época {epoch + 1}!")
                print(f"   Pesos finais: {self.weights}")
                print(f"   Bias final  : {self.bias:.4f}")
                break

        if errors > 0:
            print(f"\n⚠️ Sem convergência — {errors} erros na última época")

        return self


print("\n" + "=" * 50)
print("CLASSE PERCEPTRON IMPLEMENTADA COM SUCESSO!")
print("=" * 50)


# =============================================================================
# PARTE 3 — Treinamento: Porta Lógica AND
# =============================================================================
# AND retorna 1 SOMENTE quando ambas as entradas são 1.
# Tabela verdade:
#   (0,0)→0  (0,1)→0  (1,0)→0  (1,1)→1
#
# Geometricamente, um único ponto (1,1) está separado dos outros três —
# uma linha reta CONSEGUE separar → problema linearmente separável ✅

print("\n" + "=" * 60)
print("EXPERIMENTO 1: PORTA LÓGICA AND")
print("=" * 60)

# Dados de treinamento: 4 amostras, 2 features cada
X_and = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y_and = np.array([0, 0, 0, 1])   # Rótulos esperados

print(f"\n📊 Dataset AND:\n  X:\n{X_and}\n  y: {y_and}\n")

# Instanciar e treinar o perceptron
perceptron_and = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_and.fit(X_and, y_and)

# Avaliar: comparar rótulos esperados com previstos
predictions_and = perceptron_and.predict(X_and)

print("\n🎯 Comparação: Esperado vs Previsto")
print("-" * 45)
for i in range(len(X_and)):
    status = "✅ CORRETO" if y_and[i] == predictions_and[i] else "❌ ERRADO"
    print(f"  {X_and[i]} | Esperado: {y_and[i]} | Previsto: {predictions_and[i]} | {status}")

# Acurácia = proporção de previsões corretas (0.0 a 1.0) × 100
accuracy_and = np.mean(predictions_and == y_and) * 100
print(f"\n🎯 Acurácia: {accuracy_and:.2f}%")


# =============================================================================
# PARTE 4 — Visualização: Fronteira de Decisão + Curva de Aprendizado
# =============================================================================
# A fronteira de decisão é a linha onde: w1*x1 + w2*x2 + b = 0
# Isolando x2: x2 = -(w1*x1 + b) / w2
#
# Plotamos também os erros por época para ver se (e quando) o modelo convergiu.

def plot_decision_boundary(X, y, perceptron, title):
    """
    Plota lado a lado:
      • Gráfico esquerdo : pontos das duas classes + fronteira de decisão
      • Gráfico direito  : curva de aprendizado (erros por época)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ---- Fronteira de Decisão -----------------------------------------------
    ax = axes[0]

    # Scatter por classe: vermelho = 0, verde = 1
    ax.scatter(X[y == 0, 0], X[y == 0, 1],
               color='red', marker='o', s=250, edgecolors='black',
               linewidths=2, label='Classe 0', alpha=0.85, zorder=5)
    ax.scatter(X[y == 1, 0], X[y == 1, 1],
               color='green', marker='*', s=500, edgecolors='black',
               linewidths=2, label='Classe 1', alpha=0.85, zorder=5)

    # Calcular a fronteira de decisão
    x1_vals = np.linspace(-0.5, 1.5, 200)
    if perceptron.weights[1] != 0:   # evitar divisão por zero
        x2_vals = -(perceptron.weights[0] * x1_vals + perceptron.bias) / perceptron.weights[1]
        ax.plot(x1_vals, x2_vals, 'b-', linewidth=2.5, label='Fronteira de Decisão')

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel('$x_1$ (Entrada 1)', fontsize=13, fontweight='bold')
    ax.set_ylabel('$x_2$ (Entrada 2)', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)

    # Exibir a equação da fronteira no canto do gráfico
    eq = (f"$w_1={perceptron.weights[0]:.2f},\\ "
          f"w_2={perceptron.weights[1]:.2f},\\ "
          f"b={perceptron.bias:.2f}$")
    ax.text(0.02, 0.97, eq, transform=ax.transAxes,
            fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # ---- Curva de Aprendizado ------------------------------------------------
    ax2 = axes[1]
    epochs = range(1, len(perceptron.errors_history) + 1)
    ax2.plot(epochs, perceptron.errors_history,
             marker='o', linewidth=2, markersize=7, color='steelblue')
    ax2.fill_between(epochs, perceptron.errors_history, alpha=0.2, color='steelblue')
    ax2.set_xlabel('Época', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Número de Erros', fontsize=13, fontweight='bold')
    ax2.set_title('Curva de Aprendizado', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.3, max(perceptron.errors_history) + 1)

    # Indicador de convergência no canto
    convergiu = perceptron.errors_history[-1] == 0
    txt = "✅ Convergiu" if convergiu else "❌ Não Convergiu"
    cor = 'green' if convergiu else 'red'
    ax2.text(0.98, 0.97, txt, transform=ax2.transAxes,
             ha='right', va='top', fontsize=11, color=cor,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.show()


# Visualizar AND
plot_decision_boundary(X_and, y_and, perceptron_and,
                       'Perceptron — Porta Lógica AND')

print("\n📊 Interpretação:")
print("  • Linha azul = fronteira de decisão")
print("  • Círculos vermelhos = Classe 0 | Estrelas verdes = Classe 1")
print("  • A linha separa perfeitamente as duas classes ✅")
print(f"\n  Épocas para convergência: {len(perceptron_and.errors_history)}")
print(f"  Erros na última época   : {perceptron_and.errors_history[-1]}")


# =============================================================================
# PARTE 5 — Treinamento: Porta Lógica OR
# =============================================================================
# OR retorna 1 quando pelo menos UMA das entradas é 1.
# Tabela verdade:
#   (0,0)→0  (0,1)→1  (1,0)→1  (1,1)→1
#
# Geometricamente, apenas (0,0) é classe 0 — linearmente separável ✅

print("\n" + "=" * 60)
print("EXPERIMENTO 2: PORTA LÓGICA OR")
print("=" * 60)

X_or = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_or = np.array([0, 1, 1, 1])

print(f"\n📊 Dataset OR:\n  X:\n{X_or}\n  y: {y_or}\n")

perceptron_or = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_or.fit(X_or, y_or)

predictions_or = perceptron_or.predict(X_or)

print("\n🎯 Comparação: Esperado vs Previsto")
print("-" * 45)
for i in range(len(X_or)):
    status = "✅ CORRETO" if y_or[i] == predictions_or[i] else "❌ ERRADO"
    print(f"  {X_or[i]} | Esperado: {y_or[i]} | Previsto: {predictions_or[i]} | {status}")

accuracy_or = np.mean(predictions_or == y_or) * 100
print(f"\n🎯 Acurácia: {accuracy_or:.2f}%")

plot_decision_boundary(X_or, y_or, perceptron_or,
                       'Perceptron — Porta Lógica OR')


# =============================================================================
# PARTE 6 — Comparação: AND vs OR
# =============================================================================
# Comparar os pesos aprendidos revela a estratégia interna de cada modelo:
#
# AND tem bias mais negativo → exige AMBAS as entradas ativas para sair do zero
# OR  tem bias menos negativo → qualquer entrada já basta para ativar

print("\n" + "=" * 60)
print("COMPARAÇÃO: AND vs OR — Pesos Aprendidos")
print("=" * 60)

print(f"\n  {'Parâmetro':<12} {'AND':>10} {'OR':>10}")
print("  " + "-" * 34)
print(f"  {'Peso w₁':<12} {perceptron_and.weights[0]:>10.4f} {perceptron_or.weights[0]:>10.4f}")
print(f"  {'Peso w₂':<12} {perceptron_and.weights[1]:>10.4f} {perceptron_or.weights[1]:>10.4f}")
print(f"  {'Bias b':<12} {perceptron_and.bias:>10.4f} {perceptron_or.bias:>10.4f}")

print("\n💡 Análise:")
print("  AND — pesos grandes, bias negativo:")
print("    → Ativa apenas quando x1 E x2 são 1 (precisa de muita evidência)")
print("  OR  — pesos menores, bias menos negativo:")
print("    → Ativa quando x1 OU x2 é 1 (pouca evidência já basta)")

# Gráfico de barras comparativo
fig, ax = plt.subplots(figsize=(9, 5))
labels = ['Peso $w_1$', 'Peso $w_2$', 'Bias $b$']
x_pos = np.arange(len(labels))
w = 0.35

bars1 = ax.bar(x_pos - w/2,
               [perceptron_and.weights[0], perceptron_and.weights[1], perceptron_and.bias],
               w, label='AND', color='steelblue', edgecolor='black', alpha=0.85)
bars2 = ax.bar(x_pos + w/2,
               [perceptron_or.weights[0], perceptron_or.weights[1], perceptron_or.bias],
               w, label='OR',  color='darkorange', edgecolor='black', alpha=0.85)

for bar in list(bars1) + list(bars2):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.01 if bar.get_height() >= 0 else -0.05),
            f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=10)

ax.set_xticks(x_pos)
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylabel('Valor', fontsize=12, fontweight='bold')
ax.set_title('Comparação de Pesos: AND vs OR', fontsize=14, fontweight='bold')
ax.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
ax.legend(fontsize=12)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# =============================================================================
# PARTE 7 — Limitação: Porta Lógica XOR
# =============================================================================
# XOR retorna 1 quando as entradas são DIFERENTES.
# Tabela verdade:
#   (0,0)→0  (0,1)→1  (1,0)→1  (1,1)→0
#
# Problema: os pontos de classe 0 e classe 1 formam um padrão em "xadrez" —
# NENHUMA linha reta os separa. XOR é NÃO linearmente separável.
#
# Consequência histórica: Minsky & Papert (1969) usaram este resultado para
# demonstrar os limites do perceptron, causando o primeiro "Inverno da IA".

print("\n" + "=" * 60)
print("EXPERIMENTO 3: PORTA LÓGICA XOR — FALHA ESPERADA")
print("=" * 60)

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([0, 1, 1, 0])

print(f"\n📊 Dataset XOR:\n  X:\n{X_xor}\n  y: {y_xor}")
print("\n⚠️  XOR é NÃO linearmente separável — o perceptron irá falhar!\n")

perceptron_xor = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_xor.fit(X_xor, y_xor)

predictions_xor = perceptron_xor.predict(X_xor)

print("\n🎯 Comparação: Esperado vs Previsto")
print("-" * 45)
for i in range(len(X_xor)):
    status = "✅ CORRETO" if y_xor[i] == predictions_xor[i] else "❌ ERRADO"
    print(f"  {X_xor[i]} | Esperado: {y_xor[i]} | Previsto: {predictions_xor[i]} | {status}")

accuracy_xor = np.mean(predictions_xor == y_xor) * 100
print(f"\n🎯 Acurácia: {accuracy_xor:.2f}%")

if accuracy_xor < 100:
    print("\n⚠️  FALHA CONFIRMADA!")
    print("   Não existe configuração de pesos que resolva XOR com 1 camada.")
    print("   Solução: Redes Neurais Multicamadas (MLP) — Aula 03!")

plot_decision_boundary(X_xor, y_xor, perceptron_xor,
                       'Perceptron — Porta Lógica XOR (Falha Esperada)')

print("\n📊 Observe na curva de aprendizado:")
print("   Os erros NUNCA chegam a zero — o modelo fica preso em loop.")


# =============================================================================
# PARTE 8 — Análise do Impacto da Taxa de Aprendizado (η)
# =============================================================================
# η very baixo  (0.001) → passos minúsculos → convergência muito lenta
# η moderado    (0.1)   → equilíbrio ideal  → padrão recomendado
# η muito alto  (1.0)   → passos grandes    → pode pular a solução e oscilar
#
# Testamos 6 valores em AND e comparamos via gráfico e tabela.

print("\n" + "=" * 60)
print("EXPERIMENTO 4: IMPACTO DA TAXA DE APRENDIZADO (η)")
print("=" * 60)

learning_rates = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
results = []

# Suprimir a saída verbose do fit() durante o loop comparativo
import io
import sys

for lr in learning_rates:
    p = Perceptron(learning_rate=lr, n_iterations=100)
    captured = io.StringIO()
    sys.stdout = captured          # Redireciona saída para buffer
    p.fit(X_and, y_and)
    sys.stdout = sys.__stdout__    # Restaura saída padrão

    results.append({
        'lr'          : lr,
        'epochs'      : len(p.errors_history),
        'convergiu'   : p.errors_history[-1] == 0,
        'erros_finais': p.errors_history[-1],
        'model'       : p
    })
    status = "✅" if p.errors_history[-1] == 0 else "❌"
    print(f"  η = {lr:<6}  | Épocas: {len(p.errors_history):3d} "
          f"| Erros finais: {p.errors_history[-1]} | {status}")

# --- Gráficos das curvas de aprendizado por taxa ---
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
    ax.set_ylim(-0.3, max(r['model'].errors_history) + 1)
    txt = "✅ Convergiu" if r['convergiu'] else "❌ Não Convergiu"
    cor = 'green' if r['convergiu'] else 'red'
    ax.text(0.98, 0.97, txt, transform=ax.transAxes,
            ha='right', va='top', fontsize=9, color=cor,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85))

plt.suptitle('Impacto da Taxa de Aprendizado η — Dataset AND',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# --- Tabela comparativa ---
print("\n" + "=" * 65)
print("TABELA COMPARATIVA")
print("=" * 65)
print(f"  {'Taxa (η)':<10} {'Épocas':<10} {'Convergiu?':<14} {'Erros Finais'}")
print("  " + "-" * 52)
for r in results:
    status = "✅ Sim" if r['convergiu'] else "❌ Não"
    print(f"  {r['lr']:<10} {r['epochs']:<10} {status:<14} {r['erros_finais']}")
print("=" * 65)

print("\n💡 Regra prática:")
print("  • Comece com η = 0.1")
print("  • Dados ruidosos → reduza para 0.01")
print("  • Muito lento    → aumente para 0.5")


# =============================================================================
# PARTE 9 — Conexão com Redes Neurais Modernas e Deep Learning
# =============================================================================
# O perceptron é o "átomo" de qualquer rede neural. A evolução é direta:
#   1 neurônio  → perceptron (resolver AND/OR)
#   N neurônios em paralelo → camada
#   M camadas em série      → rede neural profunda (resolver qualquer função)
#
# O que muda ao empilhar camadas:
#   • Camadas ocultas criam REPRESENTAÇÕES INTERMEDIÁRIAS
#   • Neurônios aprendem FEATURES úteis automaticamente
#   • Funções de ativação não-lineares (ReLU, sigmoid) permitem modelar
#     qualquer fronteira de decisão — não apenas linhas retas!

print("\n" + "=" * 65)
print("DO PERCEPTRON AO DEEP LEARNING")
print("=" * 65)

timeline = [
    (1943, "McCulloch & Pitts",   "Primeiro modelo matemático de neurônio"),
    (1958, "Frank Rosenblatt",    "PERCEPTRON ← implementamos hoje!"),
    (1969, "Minsky & Papert",     "Provam limite do XOR → 1º Inverno da IA"),
    (1986, "Rumelhart & Hinton",  "Backpropagation + MLP → resolve XOR!"),
    (2012, "Krizhevsky",          "AlexNet: Deep Learning vence ImageNet"),
    (2017, "Vaswani et al.",      "Transformers → GPT, BERT, ChatGPT"),
]

for year, author, event in timeline:
    marker = "★" if year == 1958 else "•"
    print(f"\n  {marker} {year} — {author}")
    print(f"       {event}")

print("""
\n  ARQUITETURA: PERCEPTRON vs MLP
  ─────────────────────────────────────────────────────
  PERCEPTRON (1 camada):         MLP (2+ camadas):

  x₁ ─────┐                     x₁ ──┬── h₁ ──┐
           ├──→ Σ ──→ f()→ ŷ          │         ├──→ ŷ
  x₂ ─────┘                     x₂ ──┼── h₂ ──┘
                                       │
  ✅ AND, OR, NOT                      └── h₃
  ❌ XOR
                                 ✅ AND, OR, NOT, XOR
                                 ✅ Qualquer problema!
""")

# --- Visualização: Por que MLP resolve XOR? ---
# Simulamos a transformação da camada oculta:
#   h1 = OR(x1, x2)   →  nova coordenada 1
#   h2 = AND(x1, x2)  →  nova coordenada 2
# No espaço (h1, h2), o XOR se torna linearmente separável!

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Cores e marcadores por classe XOR
cores   = ['red'   if l == 0 else 'green' for l in y_xor]
marcas  = ['o'     if l == 0 else '*'     for l in y_xor]
tamanho = [250     if l == 0 else 500     for l in y_xor]

# Gráfico 1: espaço original (não separável)
ax1 = axes[0]
for i, (pt, c, m, s) in enumerate(zip(X_xor, cores, marcas, tamanho)):
    ax1.scatter(pt[0], pt[1], color=c, marker=m, s=s,
                edgecolors='black', linewidths=2, zorder=5)
    ax1.annotate(f'XOR={y_xor[i]}', pt, textcoords='offset points',
                 xytext=(8, 8), fontsize=11)
ax1.set_xlim(-0.5, 1.5); ax1.set_ylim(-0.5, 1.5)
ax1.set_xlabel('$x_1$', fontsize=13, fontweight='bold')
ax1.set_ylabel('$x_2$', fontsize=13, fontweight='bold')
ax1.set_title('XOR — Espaço Original\n(Não Separável ❌)', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.text(0.5, 0.05, 'Impossível separar com\numa linha reta!',
         transform=ax1.transAxes, ha='center', fontsize=11, color='red',
         bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.8))

# Gráfico 2: espaço da camada oculta (separável)
# h1=OR, h2=AND para cada ponto XOR
X_hidden = np.array([
    [0, 0],   # OR(0,0)=0, AND(0,0)=0 → XOR=0
    [1, 0],   # OR(0,1)=1, AND(0,1)=0 → XOR=1
    [1, 0],   # OR(1,0)=1, AND(1,0)=0 → XOR=1
    [1, 1],   # OR(1,1)=1, AND(1,1)=1 → XOR=0
])

ax2 = axes[1]
for i, (pt, c, m, s) in enumerate(zip(X_hidden, cores, marcas, tamanho)):
    ax2.scatter(pt[0], pt[1], color=c, marker=m, s=s,
                edgecolors='black', linewidths=2, zorder=5)
    ax2.annotate(f'XOR={y_xor[i]}', pt, textcoords='offset points',
                 xytext=(8, 8), fontsize=11)

# Linha de separação que funciona no espaço transformado
ax2.plot([-0.5, 1.5], [0.5, 0.5], 'b-', linewidth=2.5,
         label='Fronteira (separável!)')
ax2.set_xlim(-0.5, 1.5); ax2.set_ylim(-0.5, 1.5)
ax2.set_xlabel('$h_1$ = OR($x_1, x_2$)', fontsize=13, fontweight='bold')
ax2.set_ylabel('$h_2$ = AND($x_1, x_2$)', fontsize=13, fontweight='bold')
ax2.set_title('XOR — Espaço da Camada Oculta\n(Separável ✅)', fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.text(0.5, 0.05, 'A camada oculta\ntransforma o espaço!',
         transform=ax2.transAxes, ha='center', fontsize=11, color='green',
         bbox=dict(boxstyle='round', facecolor='honeydew', alpha=0.8))

plt.suptitle('Por que MLP resolve XOR? — Transformação de Espaço',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

print("\n💡 CONCLUSÃO:")
print("   A camada oculta TRANSFORMA o espaço de entrada num espaço onde")
print("   o problema se torna linearmente separável.")
print("   Esse é o princípio fundamental do Deep Learning!")
print("\n   Todo GPT, BERT ou ResNet começa com um único perceptron. ✨")

# =============================================================================
# FIM DO TUTORIAL
# =============================================================================
# Próximos passos (Aula 03):
#   • Implementar MLP com backpropagation
#   • Resolver XOR com rede de 2 camadas
#   • Introdução ao gradiente descendente
# =============================================================================
