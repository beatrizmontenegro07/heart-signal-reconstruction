"""Correlação 2D implementada do zero e máscaras (kernels) de filtragem.

Responsável: Georgiana.

Restrições da especificação:
- Correlação NÃO normalizada, no domínio espacial.
- Zero padding nas bordas; a saída tem as MESMAS dimensões da entrada.
- PROIBIDO usar funções prontas (scipy.signal.correlate2d, cv2.filter2D etc.).
- Correlação NÃO inverte o kernel (diferente da convolução).

Fórmula (kernel m x n, com a = m // 2 e b = n // 2):

    g(y, x) = soma_{s=-a..a} soma_{t=-b..b}  h(s, t) * f(y + s, x + t)

Ou seja: o kernel é posicionado sobre cada pixel, cada peso é multiplicado pelo
pixel que está embaixo dele, e a soma vai para o pixel central da saída.
"""

import numpy as np


def zero_pad(image: np.ndarray, pad_rows: int, pad_cols: int) -> np.ndarray:
    """Adiciona bordas de zeros ao redor da imagem.

    Exemplo com pad_rows = pad_cols = 1:

        [[1, 2],        [[0, 0, 0, 0],
         [3, 4]]   ->    [0, 1, 2, 0],
                         [0, 3, 4, 0],
                         [0, 0, 0, 0]]

    Args:
        image: matriz 2D (H, W).
        pad_rows: quantidade de linhas de zeros acima E abaixo.
        pad_cols: quantidade de colunas de zeros à esquerda E à direita.

    Returns:
        Matriz (H + 2*pad_rows, W + 2*pad_cols) com a imagem no centro.
    """
    h, w = image.shape

    # Cria uma matriz de zeros já no tamanho final...
    padded = np.zeros((h + 2 * pad_rows, w + 2 * pad_cols), dtype=np.float64)
    # ...e copia a imagem para o meio. A moldura continua com zeros.
    padded[pad_rows:pad_rows + h, pad_cols:pad_cols + w] = image

    return padded


def correlate2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlação 2D não normalizada com zero padding.

    Para cada pixel (y, x) da imagem:
      1. pega a vizinhança do mesmo tamanho do kernel, centrada em (y, x);
      2. multiplica a vizinhança pelo kernel, elemento a elemento;
      3. soma tudo e guarda em saida[y, x].

    O kernel é usado exatamente como foi escrito (sem girar), por isso é
    correlação e não convolução.

    Args:
        image: imagem 2D (H, W).
        kernel: máscara 2D (m, n) com dimensões ímpares (3x3, 5x5...).

    Returns:
        Matriz float64 (H, W), mesmas dimensões da imagem de entrada.
    """
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)

    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("A imagem e o kernel devem ser matrizes 2D")
    m, n = kernel.shape
    if m % 2 == 0 or n % 2 == 0:
        raise ValueError("O kernel deve ter dimensões ímpares (precisa de um centro)")

    h, w = image.shape
    pad_rows, pad_cols = m // 2, n // 2

    # Zero padding: assim todo pixel, inclusive os da borda, tem vizinhança completa.
    padded = zero_pad(image, pad_rows, pad_cols)
    output = np.zeros((h, w), dtype=np.float64)

    for y in range(h):
        for x in range(w):
            # Na imagem com padding, a vizinhança do pixel (y, x) começa em (y, x).
            neighborhood = padded[y:y + m, x:x + n]
            output[y, x] = np.sum(neighborhood * kernel)

    return output


def gaussian_kernel_3x3() -> np.ndarray:
    """Kernel Gaussiano 3x3: 1/16 * [[1, 2, 1], [2, 4, 2], [1, 2, 1]].

    Faz uma média ponderada da vizinhança (o centro pesa mais). Como os pesos
    somam 1, o brilho médio não muda; só as variações bruscas (ruído) diminuem.
    """
    return np.array([[1, 2, 1],
                     [2, 4, 2],
                     [1, 2, 1]], dtype=np.float64) / 16.0


def sobel_kernels() -> tuple[np.ndarray, np.ndarray]:
    """Retorna os kernels de Sobel (Sx, Sy).

    Sx = coluna da direita menos coluna da esquerda -> detecta bordas verticais.
    Sy = linha de baixo menos linha de cima       -> detecta bordas horizontais.
    """
    sx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    sy = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float64)
    return sx, sy


def smooth(image: np.ndarray) -> np.ndarray:
    """Suaviza a imagem com o kernel Gaussiano 3x3."""
    return correlate2d(image, gaussian_kernel_3x3())


def sobel_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aplica Sx e Sy na imagem e retorna (Gx, Gy)."""
    sx, sy = sobel_kernels()
    return correlate2d(image, sx), correlate2d(image, sy)


def sobel_magnitude(image: np.ndarray) -> np.ndarray:
    """Magnitude do gradiente de Sobel: sqrt(Gx^2 + Gy^2).

    Junta as bordas verticais e horizontais em uma única imagem.
    """
    gx, gy = sobel_gradients(image)
    return np.sqrt(gx ** 2 + gy ** 2)
